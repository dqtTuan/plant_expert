"""Merge the Plant Expert Qwen3-4B-Instruct-2507 adapter and export Q4_K_M on Windows."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

import numpy as np
from safetensors.numpy import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/model/llm/qlora-2000"
sys.path.insert(0, str(OUT / "tools"))
import gguf

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SHARDS = [
    "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
]


def get_shards():
    for index, digest in enumerate(SHARDS, 1):
        path = OUT / f"{index}.safetensors"
        if not path.exists():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model-{index:05d}-of-00003.safetensors"
            temp = path.with_suffix(".part")
            subprocess.run(["curl.exe", "-fL", "--retry", "2", "-o", temp, url], check=True)
        else:
            temp = path
        with temp.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != digest:
            raise ValueError(f"Wrong or incomplete base weights: {temp}")
        if temp != path:
            temp.replace(path)
        yield path


def copy_metadata(writer, reader):
    # Use the matching Ollama tokenizer and architecture, never its quantized weights.
    skip = {"general.architecture", "general.file_type", "general.quantization_version", "general.name"}
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name in skip:
            continue
        kind = field.types[0]
        subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=subtype)
    writer.add_name("Plant Qwen 4B QLoRA 2000")
    writer.add_file_type(1)


def merge_tensor(key, path, offset, shape, dtype, weights, scale):
    source = np.memmap(path, dtype=np.uint16, mode="r", offset=offset, shape=shape)
    result = np.empty(shape, dtype=dtype)
    prefix = "base_model.model." + key.removesuffix(".weight")
    a = weights.pop(prefix + ".lora_A.weight", None)
    b = weights.pop(prefix + ".lora_B.weight", None)
    if (a is None) != (b is None):
        raise ValueError(f"Incomplete LoRA pair: {key}")
    # Expand BF16 to FP32 in blocks to keep the merge within laptop RAM.
    for start in range(0, shape[0], 2048):
        rows = slice(start, start + 2048)
        block = (source[rows].astype(np.uint32) << 16).view(np.float32)
        if a is not None:
            block += scale * (b[rows] @ a)
        result[rows] = block
        if not np.isfinite(result[rows]).all():
            raise ValueError(f"Non-finite tensor: {key}")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "artifacts/model/llm/plant-qwen-adapter.zip") as archive:
        weights = load(archive.read("adapter_model.safetensors"))
        cfg = json.loads(archive.read("adapter_config.json"))
        info = json.loads(archive.read("run_info.json"))
    if info["base_model"] != MODEL or info["base_revision"] != REVISION:
        raise ValueError("This converter targets the recorded Qwen3-4B-Instruct-2507 revision.")
    if any(cfg.get(k) for k in ("use_rslora", "fan_in_fan_out", "use_dora", "alpha_pattern", "rank_pattern")):
        raise ValueError("Expected standard LoRA with uniform scaling.")
    scale = cfg["lora_alpha"] / cfg["r"]
    shards = list(get_shards())
    blobs = Path.home() / ".ollama/models/blobs"
    base = next(blobs.glob("sha256-85e4a5b7b8ef*"), None)
    if base is None:
        raise FileNotFoundError("Run ollama pull qwen3:4b-instruct-2507-q4_K_M first.")
    reader = gguf.GGUFReader(str(base))
    shapes = {t.name: tuple(t.shape[::-1]) for t in reader.tensors}
    mapper = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 36)
    merged = OUT / "merged-f16.gguf"
    writer = gguf.GGUFWriter(str(merged), "qwen3")
    copy_metadata(writer, reader)
    tensors = []
    for path in shards:
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(length))
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            shape = tuple(tensor["shape"])
            name = mapper.get_name(key, try_suffixes=(".weight",))
            if shape != shapes.pop(name) or tensor["dtype"] != "BF16":
                raise ValueError(f"Incompatible tensor: {key}")
            dtype = np.dtype("float32" if len(shape) == 1 else "float16")
            writer.add_tensor_info(name, shape, dtype, int(np.prod(shape)) * dtype.itemsize)
            offset = 8 + length + tensor["data_offsets"][0]
            tensors.append((key, path, offset, shape, dtype))
    if shapes or len(weights) != 504:
        raise ValueError("Incomplete Qwen3 weights or adapter.")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for i, tensor in enumerate(tensors):
        writer.write_tensor_data(merge_tensor(*tensor, weights, scale))
        if i % 100 == 0:
            print(f"Merged {i + 1}/{len(tensors)}", flush=True)
    writer.close()
    if weights:
        raise ValueError("Unmapped adapter weights.")
    quantizer = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/lib/ollama/llama-quantize.exe"
    final = OUT / "plant-qwen-q4_k_m.gguf"
    temp = final.with_suffix(".partial.gguf")
    subprocess.run([quantizer, merged, temp, "Q4_K_M", "4"], check=True)
    if len(gguf.GGUFReader(str(temp)).tensors) != len(tensors):
        raise ValueError("Incomplete quantized model.")
    temp.replace(final)
    print(final)


if __name__ == "__main__":
    main()
