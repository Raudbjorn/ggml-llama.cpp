import re
import struct
from pathlib import Path

import pytest
from gguf import GGUFReader, GGUFWriter, LlamaFileType
from gguf.scripts.gguf_bpw import measure


@pytest.mark.parametrize('name,value', [('Q8_CR', 512), ('Q5_CR', 513), ('Q6_CR', 514)])
def test_cr_file_type_serialization(tmp_path, name, value):
    header = (Path(__file__).resolve().parents[2] / 'include/llama.h').read_text()
    match = re.search(rf'LLAMA_FTYPE_MOSTLY_{name}\s*=\s*(\d+)', header)
    assert match is not None and int(match[1]) == value
    assert LlamaFileType[f'MOSTLY_{name}'] == value
    assert value < LlamaFileType.GUESSED

    path = tmp_path / 'file-type.gguf'
    writer = GGUFWriter(path, 'llama')
    writer.add_file_type(value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    reader = GGUFReader(path)
    assert reader.get_field('general.file_type').contents() == value


@pytest.mark.parametrize('wire_id,name,size', [
    (43, 'F8_E4M3', 128), (51, 'TURBO2_0', 34), (54, 'TURBO5_0', 82), (999, 'type 999', 65),
])
def test_bpw_uses_wire_type(tmp_path, wire_id, name, size):
    # Write the on-disk ID directly so the reader cannot share a mapping bug with the writer.
    path = tmp_path / 'wire.gguf'
    header = struct.pack('<4sIQQQ1sIQIQ', b'GGUF', 3, 1, 0, 1, b'w', 1, 128, wire_id, 0)
    path.write_bytes(header.ljust(64, b'\0') + bytes(size))
    model = measure(str(path), single=True)
    assert model.by_type == {name: [1, 128, size]}
    assert model.bpw == size * 8 / 128
    assert bool(model.warnings) == (wire_id == 999)
