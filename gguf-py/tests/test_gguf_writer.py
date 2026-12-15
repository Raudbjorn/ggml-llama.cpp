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


@pytest.mark.parametrize("dtype,wire_id,size", [
    (GGMLQuantizationType.F8_E4M3, 43, 128),
    (GGMLQuantizationType.TURBO2_0, 51, 34),
    (GGMLQuantizationType.TURBO5_0, 54, 82),
    (GGMLQuantizationType.TURBO6_0, 52, 98),
    (GGMLQuantizationType.TQ3_4S, 53, 56),
])
def test_fp8_wire_type_does_not_alias_turbo_kv(tmp_path, dtype, wire_id, size):
    path = tmp_path / "fp8.gguf"
    data = np.arange(size, dtype=np.uint8).reshape(1, size)
    writer = GGUFWriter(path, "llama")
    writer.add_tensor("weight", data, raw_dtype=dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tensor = GGUFReader(path).tensors[0]
    assert tensor.field.parts[4][0] == wire_id
    assert tensor.tensor_type == dtype
    np.testing.assert_array_equal(tensor.data, data)
