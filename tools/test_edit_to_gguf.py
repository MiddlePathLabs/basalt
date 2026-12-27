"""The published forms of a projection edit become steps on the right outputs, and refuse what is not one."""
import json
import pathlib
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import edit_to_gguf  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

MISTRAL = {"arch": "mistral5", "gguf_kv": {"mistral5.layer_pattern": "M-M*E"}}
Q = np.eye(32, 2, dtype=np.float32)


def steps(path: pathlib.Path) -> dict[str, np.ndarray]:
    f = GGUFFile(path)
    raw = path.read_bytes()
    out = {}
    for t in f.tensors:
        at = f.data_start + t.offset
        out[t.name] = np.frombuffer(raw[at:at + 4 * int(np.prod(t.shape))], "<f4").reshape(t.shape[::-1])
    return out


def change(got: dict[str, np.ndarray], name: str) -> np.ndarray:
    return got[f"{name}.output.lora_b"] @ got[f"{name}.output.lora_a"]


def test_npz_with_blocks(tmp_path):
    np.savez(tmp_path / "e.npz", Q=Q[:, :1], blocks=[0, 1, 2], kinds=["ffn", "mix", "ffn"], scales=np.float32([0.5, 0, 1.5]))
    assert edit_to_gguf.convert(tmp_path / "e.npz", MISTRAL, tmp_path / "e.gguf") == 3
    got = steps(tmp_path / "e.gguf")
    assert {n.split(".output")[0] for n in got} == {"blk.0.ffn_down", "blk.2.ffn_down_shexp", "blk.2.ffn_latent_up"}
    np.testing.assert_allclose(change(got, "blk.2.ffn_latent_up"), -1.5 * Q[:, :1] @ Q[:, :1].T)


def test_npz_with_a_row_a_layer(tmp_path):
    np.savez(tmp_path / "e.npz", Q=Q, scales=np.float32([[0.5, 0], [0, 2]]))
    deepseek = {"arch": "deepseek41", "gguf_kv": {"deepseek41.block_count": 2}}
    assert edit_to_gguf.convert(tmp_path / "e.npz", deepseek, tmp_path / "e.gguf") == 2
    got = steps(tmp_path / "e.gguf")
    np.testing.assert_allclose(change(got, "blk.0.attn_output_b"), -0.5 * Q @ Q.T)
    np.testing.assert_allclose(change(got, "blk.1.ffn_down_shexp"), -2 * Q @ Q.T)


def test_npz_with_a_direction_a_layer(tmp_path):
    np.savez(tmp_path / "e.npz", r_biproj=Q.T, r_raw=Q.T * 3, snr=np.float32([1, 2]))
    hy4 = {"arch": "hy4flash", "gguf_kv": {"hy_v4_flash.block_count": 2, "hy_v4_flash.leading_dense_block_count": 1}}
    assert edit_to_gguf.convert(tmp_path / "e.npz", hy4, tmp_path / "e.gguf") == 5
    got = steps(tmp_path / "e.gguf")
    assert {n.split(".output.")[0] for n in got} == {"blk.0.attn_output", "blk.0.ffn_down", "blk.1.attn_output", "blk.1.ffn_down_shexp",
                                                     "blk.1.ffn_routed_up"}
    np.testing.assert_allclose(change(got, "blk.1.ffn_routed_up"), -Q[:, 1:] @ Q[:, 1:].T)


def write_safetensors(path: pathlib.Path, parts: dict[str, np.ndarray]) -> None:
    head, body = {}, b""
    for name, a in parts.items():
        head[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [len(body), len(body) + a.nbytes]}
        body += a.tobytes()
    text = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)


def test_safetensors_by_layer(tmp_path):
    write_safetensors(tmp_path / "e.safetensors", {"B.1": Q, "s.1": np.float32([1, 2])})
    assert edit_to_gguf.convert(tmp_path / "e.safetensors", MISTRAL, tmp_path / "e.gguf") == 1   # layer 1 is a mixer alone
    np.testing.assert_allclose(change(steps(tmp_path / "e.gguf"), "blk.1.attn_output"), -Q @ np.diag([1, 2]) @ Q.T)


QWEN = {"gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.full_attention_interval": 2, "qwen4exp.block_count": 2,
                    "qwen4exp.expert_count": 4}}


def qwen_edit(experts: float = 1.5) -> dict[str, np.ndarray]:
    at = {"0.linear_attn.out_proj.weight": 1.5, "1.self_attn.o_proj.weight": 1.5, "1.mlp.shared_expert.down_proj.weight": 1.5,
          "1.mlp.experts.down_proj": experts}
    return {f"model.language_model.layers.{n}.{k}": v for n, s in at.items() for k, v in (("B", Q), ("s", np.float32([s])))}


def test_safetensors_by_tensor(tmp_path):
    write_safetensors(tmp_path / "e.safetensors", qwen_edit())
    assert edit_to_gguf.convert(tmp_path / "e.safetensors", QWEN, tmp_path / "e.gguf") == 3   # the experts' two are one step
    got = steps(tmp_path / "e.gguf")
    assert {n.split(".output.")[0] for n in got} == {"blk.0.ssm_out", "blk.1.attn_output", "blk.1.ffn_moe"}
    np.testing.assert_allclose(change(got, "blk.1.ffn_moe"), -1.5 * Q @ Q.T)


MUSE = {"arch": "museglimmer", "gguf_kv": {"museglimmer.block_count": 2}}


def muse_edit() -> dict[str, np.ndarray]:
    other = Q[:, ::-1].copy()
    return {"direction": Q[:, 0].copy(), "gain.0.attn": Q[:, 0].copy(), "layers.0.B": Q, "layers.0.s": np.float32([1]),
            "V.layers.0.attn.V": Q, "V.layers.0.attn.s": np.float32([1]), "V.layers.1.mlp.V": other, "V.layers.1.mlp.s": np.float32([0.5])}


def test_safetensors_by_writer(tmp_path):
    write_safetensors(tmp_path / "e.safetensors", muse_edit())
    assert edit_to_gguf.convert(tmp_path / "e.safetensors", MUSE, tmp_path / "e.gguf") == 2   # the direction itself is not a step
    got = steps(tmp_path / "e.gguf")
    np.testing.assert_allclose(change(got, "blk.0.attn_output"), -Q @ Q.T)
    np.testing.assert_allclose(change(got, "blk.1.ffn_down"), -0.5 * Q @ Q.T)
    for parts, why in (({**muse_edit(), "lm_head.V": Q}, "not a part"),
                       ({n: a for n, a in muse_edit().items() if n != "V.layers.0.attn.s"}, "one strength")):
        write_safetensors(tmp_path / "e.safetensors", parts)
        with pytest.raises(SystemExit, match=why):
            edit_to_gguf.convert(tmp_path / "e.safetensors", MUSE, tmp_path / "e.gguf")


def test_tensor_refusals(tmp_path):
    path = tmp_path / "e.safetensors"
    alone = {n: a for n, a in qwen_edit().items() if ".mlp.experts." not in n}
    for parts, why in ((qwen_edit(experts=1.0), "differ"), (alone, "differ"),
                       ({"layers.0.mlp.gate.weight.B": Q}, "not a tensor that writes"),
                       ({"layers.0.self_attn.o_proj.weight.B": Q}, "one strength")):
        write_safetensors(path, parts)
        with pytest.raises(SystemExit, match=why):
            edit_to_gguf.convert(path, QWEN, tmp_path / "e.gguf")


def test_refusals(tmp_path):
    np.savez(tmp_path / "skew.npz", Q=Q + 1, blocks=[0], kinds=["ffn"], scales=np.float32([1]))
    with pytest.raises(SystemExit, match="not orthonormal"):
        edit_to_gguf.convert(tmp_path / "skew.npz", MISTRAL, tmp_path / "e.gguf")
    np.savez(tmp_path / "far.npz", Q=Q, blocks=[3], kinds=["ffn"], scales=np.float32([1]))
    with pytest.raises(SystemExit, match="layer 3"):
        edit_to_gguf.convert(tmp_path / "far.npz", MISTRAL, tmp_path / "e.gguf")
    with pytest.raises(SystemExit, match="takes no such edit"):
        edit_to_gguf.convert(tmp_path / "far.npz", {"arch": "ernie55", "gguf_kv": {}}, tmp_path / "e.gguf")
