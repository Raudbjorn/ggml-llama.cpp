#!/usr/bin/env python3
"""Stage a local Fish backbone for conversion without copying weights."""
import argparse
import json
import re
from pathlib import Path

from runtime_assets import basename, digest_file


def verified_source(source: Path, receipt: Path, expected_revision: str | None = None, *, required=()):
    source = source.resolve(strict=True)
    verification = json.loads(receipt.read_text())
    if Path(verification["source"]).resolve() != source:
        raise ValueError("Verified source receipt does not name this checkpoint")
    hashes = verification.get("sha256")
    revision = verification.get("revision", "")
    if (not isinstance(hashes, dict) or verification.get("file_count") != len(hashes)
            or not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("Invalid verified source receipt")
    if expected_revision is not None and revision != expected_revision:
        raise ValueError("Candidate and verified source revisions differ")
    if missing := set(required) - hashes.keys():
        raise ValueError(f"Missing verified source hashes: {sorted(missing)}")
    total = 0
    for name, digest in hashes.items():
        path = source / basename(name)
        if not path.is_file():
            raise ValueError(f"Missing source file: {name}")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or digest_file(path) != digest:
            raise ValueError(f"Verified source hash mismatch: {name}")
        total += path.stat().st_size
    if total != verification.get("total_bytes"):
        raise ValueError("Verified source file sizes changed")
    return verification


def stage(source: Path, destination: Path, receipt: Path, *, expected_revision: str | None = None):
    source = source.resolve(strict=True)
    index_name = "model.safetensors.index.json"
    links = {index_name, "tokenizer.json", "tokenizer_config.json"}
    links.update(name for name in ("chat_template.jinja", "LICENSE") if (source / name).is_file())
    verification = verified_source(source, receipt, expected_revision, required=links | {"config.json"})
    config = json.loads((source / "config.json").read_text())
    if config.get("architectures") != ["FishOmniModel"] or config.get("model_type") != "fish_omni":
        raise ValueError("Expected a FishOmniModel checkpoint")
    quant = config.get("quantization_config", {})
    if quant.get("quant_method") != "bsgemm-moe" or quant.get("weight_block_size") != [128, 128]:
        raise ValueError("Only the published block-scaled FP8 Drama-3 source is supported")
    weight_map = json.loads((source / index_name).read_text())["weight_map"]
    shards = set(weight_map.values())
    if missing := shards - verification["sha256"].keys():
        raise ValueError(f"Missing verified source shard hashes: {sorted(missing)}")
    destination.mkdir(parents=True, exist_ok=False)
    config["architectures"] = ["FishOmniBackboneForCausalLM"]
    config["quantization_config"] = {**quant, "quant_method": "fp8"}
    config["drama3_export_scope"] = "backbone_only_external_audio_runtime_required"
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in sorted(links | shards):
        (destination / name).symlink_to(source / name)
    print(f"Staged backbone metadata and source links at {destination}; no audio runtime is included")
    return weight_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verified-source-receipt", required=True, type=Path)
    args = parser.parse_args()
    stage(args.source, args.destination, args.verified_source_receipt)
