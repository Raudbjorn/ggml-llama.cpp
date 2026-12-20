#!/usr/bin/env python3
"""Encode one local voice clip with the same local codec used for synthesis."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from prepare_backbone import verified_source
from runtime_assets import verified_runtime_assets
from external_audio import load_local_codec


def verified_codec_sha256(source, receipt, runtime_manifest):
    if runtime_manifest is not None:
        return verified_runtime_assets(source, runtime_manifest)["files"]["codec.pth"]["sha256"]
    return verified_source(source, receipt, required=("codec.pth",))["sha256"]["codec.pth"]


def read_reference_audio(stream):
    import soundfile

    duration_error = "Reference audio must last more than zero and at most 60 seconds"
    # Reject long recordings before copying, then decode only the bytes we hashed.
    with soundfile.SoundFile(stream) as header:
        if header.frames > header.samplerate * 60:
            raise ValueError(duration_error)
    stream.seek(0)
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as snapshot:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            snapshot.write(block)
        snapshot.seek(0)
        with soundfile.SoundFile(snapshot) as clip:
            sample_rate = clip.samplerate
            audio = clip.read(frames=sample_rate * 60 + 1, dtype="float32", always_2d=True)
    if not 0 < audio.shape[0] <= sample_rate * 60:
        raise ValueError(duration_error)
    return audio, sample_rate, digest.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    integrity = parser.add_mutually_exclusive_group(required=True)
    integrity.add_argument("--verified-source-receipt", type=Path)
    integrity.add_argument("--runtime-manifest", type=Path)
    parser.add_argument("--omni-source", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[variable] = "1"
    codec_sha256 = verified_codec_sha256(args.source, args.verified_source_receipt, args.runtime_manifest)
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0, str(args.omni_source.resolve()))
    import torchaudio
    with args.audio.open("rb") as stream:
        audio, sample_rate, audio_sha256 = read_reference_audio(stream)
    device = torch.device(args.device)
    codec = load_local_codec(args.source, device)
    waveform = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0)
    waveform = torchaudio.functional.resample(waveform, sample_rate, codec.sample_rate)
    lengths = torch.tensor([waveform.shape[-1]], device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        codes, code_lengths = codec.encode(waveform.to(device), lengths)
    codes = codes[0, :, :int(code_lengths[0])].cpu().tolist()
    reference = {"text": args.text, "vq_codes": codes,
                 "source_audio_sha256": audio_sha256,
                 "codec_sha256": codec_sha256,
                 "encode_dtype": "bfloat16_autocast" if device.type == "cuda" else "float32"}
    args.out.write_text(json.dumps([reference], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
