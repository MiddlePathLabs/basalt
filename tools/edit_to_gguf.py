#!/usr/bin/env python3
"""Write a projection edit, W' = W - s Q Q^T W on a model's residual writers, as an adapter file: --adapter takes it as a GGUF.

    python3 tools/edit_to_gguf.py EDIT PACK.basalt OUT.gguf

EDIT is one of the published forms, and PACK the model it is for:
  .npz          Q [n_embd, k] with scales [n_layers, 2] (attention, shared expert)
  .npz          Q [n_embd, k] with blocks, kinds ("mix" or "ffn") and scales, one entry each
  .npz          r_biproj [n_layers, n_embd], a direction a layer and no strengths: 1 on every layer, so that the adapter
                entry's `scale` and `layers` set them
  .safetensors  B.<layer> [n_embd, k] and s.<layer> [k], for all that writes the residual in the layer
  .safetensors  <tensor>.B [n_embd, k] and <tensor>.s [1], for each edited tensor of a Qwen4-Exp checkpoint
  .safetensors  V.layers.<layer>.<attn|mlp>.V [n_embd, k] and .s [1], for each edited writer of a Muse Glimmer checkpoint

The edit is a step on a projection's output, y - s Q (Q^T y): no weight is read or changed.
"""
from __future__ import annotations

import json
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

MAX_HEADER = 32 << 20
# the residual writers of a Qwen4-Exp checkpoint; its feed-forward's two are one step, on the sum of what they write
TENSOR = re.compile(r"(?:.*\.)?layers\.(\d+)\.(?:(linear_attn\.out_proj|self_attn\.o_proj)|mlp\.(shared_expert|experts)\.down_proj)(?:\.weight)?\.([Bs])")

# a Muse Glimmer file's writers, each basis already behind its post norm's gain, and what those bases were made from
WRITER = re.compile(r"V\.layers\.(\d+)\.(attn|mlp)\.([Vs])")
MADE_FROM = re.compile(r"direction|gain\.\d+\.(?:attn|mlp)|layers\.\d+\.[Bs]")


def writers(meta: dict) -> tuple[str, list[dict[str, list[str]]]]:
    """The architecture a GGUF names and, by layer, the tensors that write the residual after the mixer and after the MLP."""
    arch = meta.get("arch") or meta["gguf_kv"].get("general.architecture")
    if arch == "mistral5":
        after = {"-": ["ffn_down"], "E": ["ffn_down_shexp", "ffn_latent_up"]}
        # a layer is a mixer (M or *) and the MLP or the experts behind it
        return "nemochonk", [{"mix": ["attn_output"], "ffn": after.get(layer[1:], [])}
                             for layer in re.findall(r"[M*][-E]?", meta["gguf_kv"]["mistral5.layer_pattern"])]
    if arch == "deepseek41":
        return "deepseek41", [{"mix": ["attn_output_b"], "ffn": ["ffn_down_shexp"]}] * int(meta["gguf_kv"]["deepseek41.block_count"])
    if arch == "qwen4exp":
        kv = meta["gguf_kv"]
        every, ffn = int(kv["qwen4exp.full_attention_interval"]), "ffn_moe" if kv.get("qwen4exp.expert_count") else "ffn_down"
        return "qwen4exp", [{"mix": ["attn_output" if layer % every == every - 1 else "ssm_out"], "ffn": [ffn]}
                            for layer in range(int(kv["qwen4exp.block_count"]))]
    if arch == "hy4flash":
        kv = meta["gguf_kv"]
        dense = int(kv["hy_v4_flash.leading_dense_block_count"])
        return "hy4flash", [{"mix": ["attn_output"], "ffn": ["ffn_down"] if layer < dense else ["ffn_down_shexp", "ffn_routed_up"]}
                            for layer in range(int(kv["hy_v4_flash.block_count"]))]
    if arch == "museglimmer":
        return "museglimmer", [{"mix": ["attn_output"], "ffn": ["ffn_down"]}] * int(meta["gguf_kv"]["museglimmer.block_count"])
    raise SystemExit(f"{arch}: this model takes no such edit")


def safetensors(path: pathlib.Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    if size > min(MAX_HEADER, len(raw) - 8):
        raise SystemExit(f"{path}: a bad header")
    out = {}
    for name, t in json.loads(raw[8:8 + size]).items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            raise SystemExit(f"{path}: {name} is {t['dtype']}, expected F32")
        start, end = t["data_offsets"]
        out[name] = np.frombuffer(raw[8 + size + start:8 + size + end], "<f4").reshape(t["shape"])
    return out


def tensor_edits(path: pathlib.Path, t: dict[str, np.ndarray]):
    """The entries of a file with a basis and a strength for each edited tensor."""
    found: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for name, a in t.items():
        m = TENSOR.fullmatch(name)
        if m is None:
            raise SystemExit(f"{path}: {name} is not a tensor that writes the residual")
        part = found.setdefault((int(m[1]), "mix" if m[2] else m[3]), {})
        if m[4] in part:
            raise SystemExit(f"{path}: {name}: the layer has two of these")
        part[m[4]] = a
    for (layer, kind), part in found.items():
        if part.keys() != {"B", "s"} or part["B"].ndim != 2 or part["s"].size != 1:
            raise SystemExit(f"{path}: layer {layer} {kind}: expected a basis B and one strength s")
    for layer, kind in sorted(found):
        part = found[layer, kind]
        if kind != "mix":
            other = found.get((layer, "experts" if kind == "shared_expert" else "shared_expert"))
            if other is None or not np.array_equal(part["B"], other["B"]) or part["s"].item() != other["s"].item():
                raise SystemExit(f"{path}: layer {layer}: the shared and the routed experts' edits differ, and one step is made of the two")
            if kind == "experts":
                continue
        yield layer, "mix" if kind == "mix" else "ffn", part["B"], np.full(part["B"].shape[1], part["s"].item())


def writer_edits(path: pathlib.Path, t: dict[str, np.ndarray]):
    """The entries of a file with a basis and a strength for each edited writer."""
    found: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for name, a in t.items():
        m = WRITER.fullmatch(name)
        if m is not None:
            found.setdefault((int(m[1]), "mix" if m[2] == "attn" else "ffn"), {})[m[3]] = a
        elif MADE_FROM.fullmatch(name) is None:
            raise SystemExit(f"{path}: {name} is not a part of such an edit")
    for (layer, kind), part in sorted(found.items()):
        if part.keys() != {"V", "s"} or part["V"].ndim != 2 or part["s"].size != 1:
            raise SystemExit(f"{path}: layer {layer} {kind}: expected a basis V and one strength s")
        yield layer, kind, part["V"], np.full(part["V"].shape[1], part["s"].item())


def edits(path: pathlib.Path):
    """(layer, "mix" or "ffn", Q [n_embd, k], strengths [k]) of the file's entries."""
    if path.suffix == ".safetensors":
        t = safetensors(path)
        if any(name.startswith("V.") for name in t):
            yield from writer_edits(path, t)
            return
        if any(name.endswith(".B") for name in t):
            yield from tensor_edits(path, t)
            return
        for name in sorted(t):
            if name.startswith("B."):
                for kind in ("mix", "ffn"):
                    yield int(name[2:]), kind, t[name], t["s." + name[2:]]
        return
    with np.load(path, allow_pickle=False) as z:
        if "r_biproj" in z.files:
            for layer, r in enumerate(z["r_biproj"]):
                for kind in ("mix", "ffn"):
                    yield layer, kind, r[:, None], np.ones(1)
            return
        q, scales = z["Q"], z["scales"]
        if "blocks" in z.files:
            entries = zip(z["blocks"].tolist(), z["kinds"].tolist(), scales.tolist(), strict=True)
        else:
            entries = ((layer, kind, s) for layer, row in enumerate(scales.tolist()) for kind, s in zip(("mix", "ffn"), row, strict=True))
        for layer, kind, s in entries:
            yield int(layer), kind, q, np.full(q.shape[1], s)


def convert(edit: pathlib.Path, meta: dict, out: pathlib.Path) -> int:
    arch, layers = writers(meta)
    w = GGUFWriter()
    w.add("general.architecture", arch)
    w.add("general.type", "adapter")
    w.add("adapter.type", "lora")
    count = 0
    for layer, kind, q, s in edits(edit):
        if not np.any(s):
            continue
        if not 0 <= layer < len(layers) or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-3):
            raise SystemExit(f"{edit}: layer {layer} is not the model's, or its directions are not orthonormal")
        for tensor in layers[layer][kind]:
            for name, m in (("a", q.T), ("b", -q * s)):   # [k, n_embd] and [n_embd, k]
                w.add_raw(f"blk.{layer}.{tensor}.output.lora_{name}", list(m.shape[::-1]), "F32", np.ascontiguousarray(m, "<f4").tobytes())
            count += 1
    w.write(out)
    return count


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    src, pack, dst = map(pathlib.Path, sys.argv[1:])
    print(f"{dst}: {convert(src, json.loads(ModelFile(str(pack)).read('meta')), dst)} steps on outputs")
