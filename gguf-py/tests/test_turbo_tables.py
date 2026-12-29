import re
import unittest
from pathlib import Path


class TestTurboTables(unittest.TestCase):
    def test_cpu_sycl_vulkan_centroids_agree(self):
        root = Path(__file__).resolve().parents[2] / "ggml" / "src"
        pattern = r"float\s+\w+\[8\]\s*=\s*(?:float\[8\])?[({]([^})]+)[})]"

        def values(text):
            return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]

        # CPU and SYCL share this header; it holds the KV table, then the TQ3 weight table.
        header = (root / "ggml-turbo-centroids.h").read_text()
        kv, tq3 = map(values, re.findall(r"_CENTROIDS_3BIT_INIT((?:.*\\\n)+.*)", header))
        self.assertEqual((len(kv), len(tq3)), (8, 8))
        shaders = {
            "copy_to_quant.comp": [kv],
            "dequant_turbo3_0.comp": [kv],
            "flash_attn_dequant.glsl": [kv],
            "dequant_funcs.glsl": [kv, kv, tq3],
            "dequant_funcs_cm2.glsl": [kv, kv],
            "dequant_tq3_1s.comp": [tq3],
            "mul_mat_vec_tq3_1s.comp": [tq3],
            "mul_mm_funcs.glsl": [tq3],
        }
        for name, expected in shaders.items():
            with self.subTest(path=name):
                text = (root / "ggml-vulkan" / "vulkan-shaders" / name).read_text()
                self.assertEqual([values(t) for t in re.findall(pattern, text)], expected)


if __name__ == "__main__":
    unittest.main()
