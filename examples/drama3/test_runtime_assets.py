import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

import torch
from safetensors.torch import save_file
from encode_reference import read_reference_audio, verified_codec_sha256
from prepare_backbone import stage, verified_source
from runtime_assets import verified_packed_shards, verified_runtime_assets


class RuntimeAssets(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        tensors = {f"audio_decoder.test_{index}.weight": torch.zeros((2, 2), dtype=torch.bfloat16) for index in range(192)}
        save_file(tensors, self.root / "audio.safetensors")
        (self.root / "audio.index.json").write_text(json.dumps({"weight_map": {name: "audio.safetensors" for name in tensors}}))
        (self.root / "config.json").write_text(json.dumps({"architectures": ["FishOmniModel"], "model_type": "fish_omni"}))
        for name in ("tokenizer.json", "tokenizer_config.json", "LICENSE", "codec.pth"):
            (self.root / name).write_text("fixture")
        self.gguf = self.root / "model.gguf"
        self.gguf.write_bytes(b"GGUF-fixture")
        def identity(path):
            return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.manifest = {"schema_version": 1, "artifact_kind": "drama3-runtime-assets", "source_repo": "fishaudio/drama-3",
                         "source_revision": "a" * 40, "audio_index": "audio.index.json", "audio_tensor_count": 192,
                         "audio_tensors": {name: {"shape": [2, 2], "dtype": "BF16"} for name in tensors},
                         "files": {p.name: identity(p) for p in self.root.iterdir() if p != self.gguf}, "gguf": identity(self.gguf)}
        self.path = self.root / "runtime-manifest.json"

    def tearDown(self):
        self.temporary.cleanup()

    def verify(self):
        self.path.write_text(json.dumps(self.manifest))
        return verified_runtime_assets(self.root, self.path, self.gguf)

    def test_audio_only_bundle(self):
        self.assertEqual(self.verify()["audio_tensor_count"], 192)

    def source_receipt(self, omit=None):
        files = [p for p in self.root.iterdir() if p.name not in (omit, self.path.name)]
        self.path.write_text(json.dumps({
            "source": str(self.root), "revision": "a" * 40, "file_count": len(files),
            "total_bytes": sum(p.stat().st_size for p in files),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        }))
        return self.path

    def test_reference_codec_must_be_covered_and_unchanged(self):
        with self.assertRaisesRegex(ValueError, "codec.pth"):
            verified_codec_sha256(self.root, self.source_receipt(omit="codec.pth"), None)
        receipt = self.source_receipt()
        self.assertEqual(verified_codec_sha256(self.root, receipt, None), hashlib.sha256(b"fixture").hexdigest())
        (self.root / "codec.pth").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "codec.pth"):
            verified_codec_sha256(self.root, receipt, None)

    def test_source_checks_all_hashes_not_just_required_files(self):
        receipt = self.source_receipt()
        shard = self.root / "audio.safetensors"
        shard.write_bytes(b"x" * shard.stat().st_size)
        with self.assertRaisesRegex(ValueError, shard.name):
            verified_source(self.root, receipt, required=("codec.pth",))

    def test_stage_rejects_unverified_links_before_creating_destination(self):
        config = json.loads((self.root / "config.json").read_text())
        config["quantization_config"] = {"quant_method": "bsgemm-moe", "weight_block_size": [128, 128]}
        (self.root / "config.json").write_text(json.dumps(config))
        (self.root / "audio.index.json").rename(self.root / "model.safetensors.index.json")
        (self.root / "chat_template.jinja").write_text("template")
        destination = self.root / "stage"
        for name in ("config.json", "model.safetensors.index.json", "audio.safetensors",
                     "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
            with self.subTest(omit=name), self.assertRaisesRegex(ValueError, name):
                stage(self.root, destination, self.source_receipt(omit=name))
            self.assertFalse(destination.exists())
        with self.assertRaisesRegex(ValueError, "revision"):
            stage(self.root, destination, self.source_receipt(), expected_revision="b" * 40)
        self.assertFalse(destination.exists())

    def test_packed_shard_must_have_one_matching_receipt(self):
        name = "audio.safetensors"
        record = {"file": name, **self.manifest["files"][name]}
        for shard, records in ((name, []), (name, [record, record]), ("../other", [record]),
                               ("missing.safetensors", [record]), (name, [{**record, "sha256": "0" * 64}]),
                               (name, [{**record, "bytes": 1}])):
            with self.subTest(shard=shard, records=records), self.assertRaises(ValueError):
                verified_packed_shards(self.root, records, [{"shard": shard}])
        self.assertEqual(verified_packed_shards(self.root, [record], [{"shard": name}]), {name})

    def test_reference_audio_duration_and_digest_follow_the_open_clip(self):
        path = self.root / "reference.wav"
        for frames in (0, 60 * 8000 + 1, 60 * 8000):
            with wave.open(str(path), "wb") as clip:
                clip.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                clip.writeframes(b"\0\0" * frames)
            with self.subTest(frames=frames), path.open("rb") as stream:
                if frames != 60 * 8000:
                    with self.assertRaisesRegex(ValueError, "60 seconds"):
                        read_reference_audio(stream)
                    continue
                expected = hashlib.sha256(path.read_bytes()).hexdigest()
                path.rename(self.root / "original.wav")
                path.write_bytes(b"replacement")
                audio, rate, digest = read_reference_audio(stream)
                self.assertEqual((audio.shape, rate, digest), ((frames, 1), 8000, expected))

    def test_setup_rejects_untracked_omni_modules_before_install(self):
        omni = self.root / "omni"
        env = {"PATH": os.environ["PATH"], "HOME": str(self.root), "GIT_CONFIG_NOSYSTEM": "1"}
        subprocess.run(["git", "init", "-q", omni], env=env, check=True)
        (omni / "shadow.py").write_text("x = 1")
        script = Path(__file__).with_name("setup_runtime.sh")
        for exclude in ("", "*.py\n"):
            (omni / ".git/info/exclude").write_text(exclude)
            result = subprocess.run(["bash", script, self.root / "venv", omni], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("clean", result.stderr)
            self.assertFalse((self.root / "venv").exists())

    def test_corrupt_assets_and_model(self):
        for filename in ("codec.pth", "model.gguf"):
            with self.subTest(filename=filename):
                path = self.root / filename
                before = path.read_bytes()
                path.write_bytes(b"x" * len(before))
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    self.verify()
                path.write_bytes(before)

    def test_census_shape_and_missing_tensor(self):
        name = next(iter(self.manifest["audio_tensors"]))
        self.manifest["audio_tensors"][name]["shape"] = [4]
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            self.verify()
        del self.manifest["audio_tensors"][name]
        with self.assertRaisesRegex(ValueError, "192-tensor census"):
            self.verify()

    def test_manifest_path_escape(self):
        self.manifest["files"]["../escape"] = self.manifest["gguf"]
        with self.assertRaisesRegex(ValueError, "basenames"):
            self.verify()

    def test_extra_and_missing_actual_tensor(self):
        original = {name: torch.zeros((2, 2), dtype=torch.bfloat16) for name in self.manifest["audio_tensors"]}
        for mutation in ("extra", "missing"):
            with self.subTest(mutation=mutation):
                tensors = dict(original)
                if mutation == "extra":
                    tensors["audio_decoder.unindexed.weight"] = torch.zeros((2, 2), dtype=torch.bfloat16)
                else:
                    del tensors[next(iter(tensors))]
                shard = self.root / "audio.safetensors"
                save_file(tensors, shard)
                self.manifest["files"][shard.name] = {"bytes": shard.stat().st_size, "sha256": hashlib.sha256(shard.read_bytes()).hexdigest()}
                with self.assertRaisesRegex(ValueError, "shard tensor census"):
                    self.verify()


if __name__ == "__main__":
    unittest.main()
