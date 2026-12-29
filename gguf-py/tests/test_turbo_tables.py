import re
import unittest
from pathlib import Path


class TestTurboTables(unittest.TestCase):
    def test_cpu_sycl_vulkan_centroids_agree(self):
        root = Path(__file__).resolve().parents[2] / "ggml" / "src"
        paths = [
            "ggml-vulkan/vulkan-shaders/copy_to_quant.comp",
            "ggml-vulkan/vulkan-shaders/dequant_turbo3_0.comp",
            "ggml-vulkan/vulkan-shaders/dequant_funcs.glsl",
            "ggml-vulkan/vulkan-shaders/dequant_funcs_cm2.glsl",
            "ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl",
        ]
        pattern = r"float\s+\w+\[8\]\s*=\s*(?:float\[8\])?[({]([^})]+)[})]"

        def values(text):
            return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]

        # CPU and SYCL share this header; it holds the KV table, then the TQ3 weight table.
        header = (root / "ggml-turbo-centroids.h").read_text()
        kv, tq3 = map(values, re.findall(r"_CENTROIDS_3BIT_INIT((?:.*\\\n)+.*)", header))
        self.assertEqual((len(kv), len(tq3)), (8, 8))
        for path in paths:
            with self.subTest(path=path):
                tables = [values(t) for t in re.findall(pattern, (root / path).read_text())]
                self.assertIn(kv, tables)
                for table in tables:
                    self.assertIn(table, (kv, tq3))


if __name__ == "__main__":
    unittest.main()
