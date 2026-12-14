import numpy as np
import pytest

from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter


@pytest.mark.parametrize("use_temp_file", [False, True])
def test_tensor_filter_preserves_data_offsets(tmp_path, use_temp_file):
    path = tmp_path / "filtered.gguf"
    data = np.arange(32, dtype=np.float32).reshape(1, 32)
    writer = GGUFWriter(path, "qwen4exp", use_temp_file=use_temp_file,
                        tensor_filter=lambda name: name != "excluded")
    writer.add_tensor("first", data)
    writer.add_tensor("excluded", data + 100)
    writer.add_tensor("last", data + 200)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tensors = GGUFReader(path).tensors
    assert [t.name for t in tensors] == ["first", "last"]
    np.testing.assert_array_equal(tensors[0].data, data)
    np.testing.assert_array_equal(tensors[1].data, data + 200)


def test_fp8_wire_type_does_not_alias_turbo_kv(tmp_path):
    path = tmp_path / "fp8.gguf"
    data = np.arange(128, dtype=np.uint8).reshape(1, 128)
    writer = GGUFWriter(path, "llama")
    writer.add_tensor("weight", data, raw_dtype=GGMLQuantizationType.F8_E4M3)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tensor = GGUFReader(path).tensors[0]
    assert tensor.field.parts[4][0] == 43
    assert tensor.tensor_type == GGMLQuantizationType.F8_E4M3
    np.testing.assert_array_equal(tensor.data, data)
