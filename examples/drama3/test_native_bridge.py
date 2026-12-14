import argparse
import os
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import gguf

from native_bridge import NativeBridge


def fixture(path, embedding_type, *, attention=False):
    embeddings = np.sin(np.arange(128 * 32, dtype=np.float32).reshape(128, 32) * 0.013)
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_name("Drama bridge protocol fixture")
    writer.add_block_count(1)
    writer.add_context_length(64)
    writer.add_embedding_length(32)
    writer.add_feed_forward_length(64)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_dimension_count(16)
    writer.add_tokenizer_model("llama")
    writer.add_token_list([str(index) for index in range(128)])
    writer.add_token_scores([0.0] * 128)
    writer.add_token_types([1] * 128)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)
    writer.add_unk_token_id(2)
    encoded = gguf.quantize(embeddings, embedding_type)
    writer.add_tensor("token_embd.weight", encoded, raw_dtype=embedding_type)
    writer.add_tensor("output.weight", embeddings)
    output_norm = np.linspace(0.5, 1.5, 32, dtype=np.float32)
    writer.add_tensor("output_norm.weight", output_norm)
    for name in ("blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"):
        writer.add_tensor(name, np.ones(32, dtype=np.float32))
    projection = np.eye(32, dtype=np.float32) if attention else np.zeros((32, 32), dtype=np.float32)
    for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        writer.add_tensor(f"blk.0.{name}.weight", projection)
    for name in ("ffn_gate", "ffn_up"):
        writer.add_tensor(f"blk.0.{name}.weight", np.zeros((64, 32), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_down.weight", np.zeros((32, 64), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return gguf.dequantize(encoded, embedding_type), embeddings, output_norm


class BridgeDeadlineTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "waitpid checks child ownership on POSIX")
    def test_failed_startup_reaps_process(self):
        with tempfile.TemporaryDirectory() as directory:
            pid = Path(directory) / "pid"
            code = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
print(sys.argv[2], end="", flush=True)
time.sleep(60)
"""
            for reply, error in (("{", TimeoutError), ("bad json\n", ValueError)):
                with self.subTest(reply=reply):
                    with self.assertRaises(error):
                        NativeBridge([sys.executable, "-c", code, str(pid), reply], timeout=1)
                    with self.assertRaises(ChildProcessError):
                        os.waitpid(int(pid.read_text()), os.WNOHANG)

    def test_stalled_exchange_reaps_process(self):
        # A readable pipe is not a complete JSON line. Also cover a blocked writer.
        for request in ({"reset": True}, {"data": "x" * 1_000_000}):
            with self.subTest(size=len(request.get("data", ""))):
                code = 'import time; print(\'{"ready":true}\', flush=True); print("{", end="", flush=True); time.sleep(60)'
                bridge = NativeBridge([sys.executable, "-c", code], timeout=1)
                with self.assertRaises(TimeoutError):
                    bridge.request(request)
                self.assertIsNotNone(bridge.process.returncode)
                bridge.close()

    def test_stalled_shutdown_reaps_process(self):
        code = 'import sys,time; print(\'{"ready":true}\', flush=True); sys.stdin.read(); time.sleep(60)'
        bridge = NativeBridge([sys.executable, "-c", code], timeout=1)
        with self.assertRaises(TimeoutError):
            bridge.close()
        self.assertIsNotNone(bridge.process.returncode)


def check_reset(binary, path, kind):
    embeddings, _, _ = fixture(path, kind, attention=True)
    command = [str(binary.resolve()), str(path), "0", "32"]
    request = {"embeddings": embeddings[[3, 17]].tolist(), "candidate_ids": [2, 9]}
    with closing(NativeBridge(command, timeout=30)) as fresh:
        expected = fresh.request(request)
    with closing(NativeBridge(command, timeout=30)) as used:
        used.request({**request, "embeddings": embeddings[[31, 42, 53]].tolist()})
        before = used.request(request)
        assert before["position"] == 3
        assert not np.allclose(before["hidden_states"], expected["hidden_states"])
        assert used.request({"reset": True}) == {"reset": True}
        after = used.request(request)
        assert after["position"] == expected["position"] == 0
        for key in ("hidden_states", "candidate_logits"):
            np.testing.assert_allclose(after[key], expected[key], rtol=2e-6, atol=2e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        for kind in (gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q8_0):
            path = Path(directory) / f"{kind.name}.gguf"
            expected_embeddings, head, norm_weights = fixture(path, kind)
            command = [str(args.binary.resolve()), str(path), "0", "32"]
            with closing(NativeBridge(command, timeout=30)) as bridge:
                ready = bridge.ready
                assert ready["ready"] and ready["n_embd"] == 32
                ids = [3, 17, 31]
                actual_embeddings = np.array(bridge.request({"token_ids": ids})["token_embeddings"], dtype=np.float32)
                np.testing.assert_allclose(actual_embeddings, expected_embeddings[ids], rtol=0, atol=1e-7)
                result = bridge.request({"embeddings": actual_embeddings.tolist(), "candidate_ids": [2, 9]})
                assert result["timings"]["decode_synchronized_seconds"] >= 0
                assert result["timings"]["output_gather_seconds"] >= 0
                # Every residual projection is zero, so the output is only the final RMS norm.
                expected_hidden = actual_embeddings / np.sqrt(np.mean(actual_embeddings ** 2, axis=-1, keepdims=True) + 1e-6) * norm_weights
                np.testing.assert_allclose(result["hidden_states"], expected_hidden, rtol=2e-6, atol=2e-6)
                np.testing.assert_allclose(result["candidate_logits"], expected_hidden @ head[[2, 9]].T, rtol=2e-5, atol=2e-5)
            check_reset(args.binary, path.with_name(f"{kind.name}-reset.gguf"), kind)
            print(f"{kind.name}: native embedding rows, final-norm hidden states, logits and reset passed")


if __name__ == "__main__":
    main()
