import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from external_audio import codec_indices, staged_outputs, success_outputs, verified_audio_inputs


class AudioInputs(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name)
        self.receipt = self.source / "receipt.json"
        self.shard = self.source / "audio.safetensors"
        self.codec = self.source / "codec.pth"
        for name in ("config.json", "tokenizer.json", self.shard.name):
            (self.source / name).write_bytes(b"{}")
        self.codec.write_bytes(b"codec")
        index = {"weight_map": {"audio_decoder.weight": self.shard.name}}
        (self.source / "model.safetensors.index.json").write_text(json.dumps(index))
        files = list(self.source.iterdir())
        hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        self.reference = {"codec_sha256": hashes[self.codec.name]}
        self.verification = {"source": str(self.source), "revision": "a" * 40, "sha256": hashes,
                             "file_count": len(files), "total_bytes": sum(path.stat().st_size for path in files)}

    def verify(self, *references):
        self.receipt.write_text(json.dumps(self.verification))
        return verified_audio_inputs(self.source, None, references, receipt=self.receipt)

    def test_matching_reference_uses_receipt_revision(self):
        revision, _, _ = self.verify(self.reference)
        self.assertEqual(revision, "a" * 40)

    def test_rejects_legacy_and_mismatched_references(self):
        for reference in ({}, {"codec_sha256": "0" * 64}):
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, "encode_reference.py"):
                self.verify(self.reference, reference)

    def test_rejects_same_size_codec_change(self):
        self.codec.write_bytes(b"other")
        with self.assertRaises(ValueError):
            self.verify()

    def test_rejects_unverified_assets_even_when_present(self):
        for path in (self.shard, self.codec):
            with self.subTest(path=path):
                digest = self.verification["sha256"].pop(path.name)
                self.verification["file_count"] -= 1
                self.verification["total_bytes"] -= path.stat().st_size
                with self.assertRaises(ValueError):
                    self.verify()
                self.verification["sha256"][path.name] = digest
                self.verification["file_count"] += 1
                self.verification["total_bytes"] += path.stat().st_size

    def test_codec_clamp_does_not_change_sampled_frames(self):
        rows = torch.tensor([[15, 1024, 5], [16, 11, 20]])
        indices = codec_indices(rows, torch.device("cpu"))
        indices.clamp_(max=1023)
        self.assertEqual(indices.tolist(), [[[1023, 11], [5, 20]]])
        self.assertEqual(rows.tolist(), [[15, 1024, 5], [16, 11, 20]])


class AudioPublication(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name) / "speech.wav"

    def test_preflight_rejects_report_directory(self):
        report = self.out.with_suffix(".run.json")
        report.mkdir()
        with self.assertRaises(FileExistsError):
            success_outputs(self.out)
        self.assertTrue(report.is_dir())

    def test_late_collision_preserves_other_writer_and_allows_retry(self):
        report = self.out.with_suffix(".run.json")
        with self.assertRaises(FileExistsError):
            with staged_outputs(success_outputs(self.out)) as staged:
                for path in staged:
                    path.write_bytes(b"ours")
                report.write_bytes(b"theirs")
        self.assertEqual(list(self.out.parent.iterdir()), [report])
        self.assertEqual(report.read_bytes(), b"theirs")
        report.unlink()
        with staged_outputs(success_outputs(self.out)) as staged:
            for path in staged:
                path.write_bytes(b"retry")
            self.assertFalse(self.out.with_suffix(".complete.json").exists())
        self.assertEqual({path.name for path in self.out.parent.iterdir()},
                         {"speech.wav", "speech.frames.json", "speech.run.json", "speech.complete.json"})


if __name__ == "__main__":
    unittest.main()
