#!/usr/bin/env python3
"""DeepSeek-V4.1 DSpark 3-layer draft model (llama.cpp "dflash" GGUF) -> distributed-llama .m

Usage:
  python3 convert-dspark-dsv41-gguf.py <dspark.gguf> <out.m> [--dry-run]

Layout:
  Header (magic 0xA00ABD1): dim, n_layers(3), n_heads(64), head_dim(512), rotary_dim(64),
    q_lora_rank(1280), o_lora_rank(1024), o_groups(8), sliding_window(128), rope_theta(10000),
    n_experts(128), n_active_experts(3), moe_hidden_dim(2304), shared_hidden_dim(2304),
    routed_scale_x1000(1500), swiglu_limit_x1000(10000), hc_count(4), hc_sinkhorn_iters(20),
    vocab_size(129280), block_size(5), noise_token_id(128799), markov_rank(256),
    n_target_layers(3), target_layer_0(37), target_layer_1(38), target_layer_2(39),
    weights_float_type(Q80), expert_float_type(MXFP4).

  Weights (in exact load order):
    1. dspark_fc:          Q80   (dim, n_target_layers * dim)         <- fc.weight (15360, 5120)
    2. dspark_enc_norm:    F32   (dim,)                               <- enc.output_norm.weight
    3. For il = 0..n_layers-1:
       - hc_attn_{fn,base,scale} F32 contiguous
       - attn_norm F32, wq_a Q80, q_a_norm F32, wq_b Q80, wkv Q80, kv_norm F32, sinks F32, wo_a Q80, wo_b Q80
       - hc_ffn_{fn,base,scale}  F32 contiguous
       - ffn_norm F32, moe_gate F32, moe_bias F32, moe_w1 MXFP4, moe_w3 MXFP4, moe_w2 MXFP4,
         sh_w1 Q80, sh_w3 Q80, sh_w2 Q80
    4. dspark_output_norm: F32   (dim,)                               <- output_norm.weight
    5. dspark_markov_w1:   Q80   (vocab, markov_rank)                 <- markov_w1.weight (256, 129280) BF16->Q80
    6. dspark_markov_w2:   Q80   (vocab, markov_rank)                 <- markov_w2.weight (256, 129280) BF16->Q80
    7. dspark_conf_proj:   F32   (dim + markov_rank,)                 <- conf_proj.weight (5376, 1) F32
"""
import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llm/src/llama.cpp/gguf-py")))
from gguf import GGUFReader

DSPARK_MAGIC = 0xA00ABD1
F32, F16, Q40, Q80, MXFP4 = 0, 1, 2, 3, 4
TYPE_NAMES = {F32: "f32", F16: "f16", Q40: "q40", Q80: "q80", MXFP4: "mxfp4"}
Q80_BLOCK = 34
MXFP4_BLOCK = 17

HEADER_KEYS = {k: i for i, k in enumerate([
    "version", "dim", "n_layers", "n_heads", "n_kv_heads", "head_dim", "rotary_dim",
    "q_lora_rank", "o_lora_rank", "o_groups", "sliding_window", "rope_theta",
    "n_experts", "n_active_experts", "moe_hidden_dim", "shared_hidden_dim",
    "routed_scale_x1000", "swiglu_limit_x1000", "hc_count", "hc_sinkhorn_iters",
    "vocab_size", "block_size", "noise_token_id", "markov_rank",
    "n_target_layers", "target_layer_0", "target_layer_1", "target_layer_2",
    "weights_float_type", "expert_float_type",
])}

def dequant_to_f32(t):
    nm = t.tensor_type.name
    d = np.asarray(t.data)
    if nm == "F32":
        return d.astype(np.float32, copy=False).reshape(-1)
    if nm == "F16":
        return d.astype(np.float32).reshape(-1)
    if nm == "BF16":
        return (d.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"{t.name}: unexpected type {nm} for dequant")

def quantize_f32_to_q80_chunk(arr_f32):
    x = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0).astype(np.float32)[:, None]
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], Q80_BLOCK), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

def raw_chunks(t, expected_type, expected_shape, chunk_bytes=64 * 1024 * 1024):
    if t.tensor_type.name != expected_type:
        raise ValueError(f"{t.name}: expected {expected_type}, got {t.tensor_type.name}")
    got = tuple(int(x) for x in t.shape)
    if got != tuple(expected_shape):
        raise ValueError(f"{t.name}: expected {expected_shape}, got {got}")
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    for pos in range(0, raw.size, chunk_bytes):
        yield raw[pos : pos + chunk_bytes].tobytes()

def n_bytes_of(typ, shape):
    n = int(np.prod(shape))
    if typ == F32: return n * 4
    if typ == Q80: return (n // 32) * Q80_BLOCK
    if typ == MXFP4: return (n // 32) * MXFP4_BLOCK
    raise ValueError(typ)

def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    dry_run = "--dry-run" in args
    pos = [a for a in args if not a.startswith("--")]
    in_path, out_path = pos[0], pos[1]

    r = GGUFReader(in_path)
    ts = {t.name: t for t in r.tensors}
    def kv(k, default=None):
        f = r.fields.get(k)
        return default if f is None else f.contents()

    A = "dflash."
    dim = int(kv(A + "embedding_length"))
    n_layers = int(kv(A + "block_count"))
    n_heads = int(kv(A + "attention.head_count"))
    n_kv_heads = int(kv(A + "attention.head_count_kv"))
    head_dim = int(kv(A + "attention.key_length"))
    rotary_dim = int(kv(A + "rope.dimension_count"))
    q_lora = int(kv(A + "attention.q_lora_rank"))
    o_lora = int(kv(A + "attention.output_lora_rank"))
    o_groups = int(kv(A + "attention.output_group_count"))
    swa = int(kv(A + "attention.sliding_window"))
    rope_theta = int(round(float(kv(A + "rope.freq_base"))))
    n_experts = int(kv(A + "expert_count"))
    n_active = int(kv(A + "expert_used_count"))
    ff_exp = int(kv(A + "expert_feed_forward_length"))
    ff_sh = ff_exp * int(kv(A + "expert_shared_count"))
    hc = int(kv(A + "hyper_connection.count"))
    hc_dim = hc * dim
    hc_mix_dim = (2 + hc) * hc
    hc_sinkhorn = int(kv(A + "hyper_connection.sinkhorn_iterations"))
    vocab = len(kv("tokenizer.ggml.tokens"))
    block_size = int(kv(A + "block_size"))
    noise_id = int(kv("tokenizer.ggml.mask_token_id"))
    target_layers = [int(x) for x in kv(A + "target_layers")]
    assert len(target_layers) == 3, target_layers
    markov_rank = int(ts["markov_w1.weight"].shape[0])
    group_in = (n_heads // o_groups) * head_dim

    header = {
        "version": 1, "dim": dim, "n_layers": n_layers, "n_heads": n_heads, "n_kv_heads": n_kv_heads,
        "head_dim": head_dim, "rotary_dim": rotary_dim, "q_lora_rank": q_lora, "o_lora_rank": o_lora,
        "o_groups": o_groups, "sliding_window": swa, "rope_theta": rope_theta,
        "n_experts": n_experts, "n_active_experts": n_active, "moe_hidden_dim": ff_exp, "shared_hidden_dim": ff_sh,
        "routed_scale_x1000": int(round(float(kv(A + "expert_weights_scale")) * 1000.0)),
        "swiglu_limit_x1000": int(round(float(kv(A + "swiglu_clamp_exp")[0]) * 1000.0)),
        "hc_count": hc, "hc_sinkhorn_iters": hc_sinkhorn, "vocab_size": vocab,
        "block_size": block_size, "noise_token_id": noise_id, "markov_rank": markov_rank,
        "n_target_layers": len(target_layers),
        "target_layer_0": target_layers[0], "target_layer_1": target_layers[1], "target_layer_2": target_layers[2],
        "weights_float_type": Q80, "expert_float_type": MXFP4,
    }

    items = []
    def add_f32(name, layer, src_name, shape):
        t = ts[src_name]
        assert int(np.prod(t.shape)) == int(np.prod(shape)), (src_name, t.shape, shape)
        items.append((name, layer, F32, shape, src_name, lambda t=t: (yield np.ascontiguousarray(dequant_to_f32(t), dtype=np.float32).tobytes())))

    def add_q80(name, layer, src_name, shape, gguf_shape):
        t = ts[src_name]
        assert tuple(int(x) for x in t.shape) == tuple(gguf_shape), (src_name, t.shape, gguf_shape)
        if t.tensor_type.name == "Q8_0":
            items.append((name, layer, Q80, shape, src_name, lambda t=t, gs=gguf_shape: raw_chunks(t, "Q8_0", gs)))
        else:
            def prod(t=t):
                f = dequant_to_f32(t)
                step = 32 * 65536
                for pos in range(0, f.size, step):
                    yield quantize_f32_to_q80_chunk(f[pos : pos + step])
            items.append((name, layer, Q80, shape, src_name, prod))

    def add_mxfp4(name, layer, src_name, shape, gguf_shape):
        t = ts[src_name]
        items.append((name, layer, MXFP4, shape, src_name, lambda t=t, gs=gguf_shape: raw_chunks(t, "MXFP4", gs)))

    add_q80("dspark_fc", 0, "fc.weight", (dim, len(target_layers) * dim), (len(target_layers) * dim, dim))
    add_f32("dspark_enc_norm", 0, "enc.output_norm.weight", (dim,))

    for il in range(n_layers):
        b = f"blk.{il}"
        add_f32("dspark_hc_attn_fn", il, f"{b}.hc_attn_fn.weight", (hc_mix_dim, hc_dim))
        add_f32("dspark_hc_attn_base", il, f"{b}.hc_attn_base.weight", (hc_mix_dim,))
        add_f32("dspark_hc_attn_scale", il, f"{b}.hc_attn_scale.weight", (3,))
        add_f32("dspark_attn_norm", il, f"{b}.attn_norm.weight", (dim,))
        add_q80("dspark_wq_a", il, f"{b}.attn_q_a.weight", (q_lora, dim), (dim, q_lora))
        add_f32("dspark_attn_q_a_norm", il, f"{b}.attn_q_a_norm.weight", (q_lora,))
        add_q80("dspark_wq_b", il, f"{b}.attn_q_b.weight", (n_heads * head_dim, q_lora), (q_lora, n_heads * head_dim))
        add_q80("dspark_wkv", il, f"{b}.attn_kv.weight", (head_dim, dim), (dim, head_dim))
        add_f32("dspark_attn_kv_norm", il, f"{b}.attn_kv_a_norm.weight", (head_dim,))
        add_f32("dspark_attn_sinks", il, f"{b}.attn_sinks.weight", (n_heads,))
        add_q80("dspark_wo_a", il, f"{b}.attn_output_a.weight", (o_groups, o_lora, group_in), (group_in, o_groups * o_lora))
        add_q80("dspark_wo_b", il, f"{b}.attn_output_b.weight", (dim, o_groups * o_lora), (o_groups * o_lora, dim))

        add_f32("dspark_hc_ffn_fn", il, f"{b}.hc_ffn_fn.weight", (hc_mix_dim, hc_dim))
        add_f32("dspark_hc_ffn_base", il, f"{b}.hc_ffn_base.weight", (hc_mix_dim,))
        add_f32("dspark_hc_ffn_scale", il, f"{b}.hc_ffn_scale.weight", (3,))
        add_f32("dspark_ffn_norm", il, f"{b}.ffn_norm.weight", (dim,))
        add_f32("dspark_moe_gate", il, f"{b}.ffn_gate_inp.weight", (n_experts, dim))
        add_f32("dspark_moe_bias", il, f"{b}.exp_probs_b.bias", (n_experts,))
        add_mxfp4("dspark_moe_w1", il, f"{b}.ffn_gate_exps.weight", (n_experts, ff_exp, dim), (dim, ff_exp, n_experts))
        add_mxfp4("dspark_moe_w3", il, f"{b}.ffn_up_exps.weight", (n_experts, ff_exp, dim), (dim, ff_exp, n_experts))
        add_mxfp4("dspark_moe_w2", il, f"{b}.ffn_down_exps.weight", (n_experts, dim, ff_exp), (ff_exp, dim, n_experts))
        add_q80("dspark_sh_w1", il, f"{b}.ffn_gate_shexp.weight", (ff_sh, dim), (dim, ff_sh))
        add_q80("dspark_sh_w3", il, f"{b}.ffn_up_shexp.weight", (ff_sh, dim), (dim, ff_sh))
        add_q80("dspark_sh_w2", il, f"{b}.ffn_down_shexp.weight", (dim, ff_sh), (ff_sh, dim))

    add_f32("dspark_output_norm", 0, "output_norm.weight", (dim,))
    add_q80("dspark_markov_w1", 0, "markov_w1.weight", (vocab, markov_rank), (markov_rank, vocab))
    add_q80("dspark_markov_w2", 0, "markov_w2.weight", (vocab, markov_rank), (markov_rank, vocab))
    add_f32("dspark_conf_proj", 0, "conf_proj.weight", (dim + markov_rank,))

    used = {it[4] for it in items}
    unused = sorted(set(ts.keys()) - used)
    assert not unused, f"Unmapped DSpark tensors: {unused}"

    header_data = b"".join(struct.pack("ii", HEADER_KEYS[k], int(v)) for k, v in header.items())
    header_size = 8 + len(header_data)
    offset = header_size
    manifest = {"header": header, "header_size": header_size, "tensors": []}
    for i, (nm, lay, typ, shp, src_nm, _) in enumerate(items):
        nb = n_bytes_of(typ, shp)
        manifest["tensors"].append({"index": i, "name": nm, "layer": lay, "type": TYPE_NAMES[typ], "shape": list(shp), "offset": offset, "bytes": nb, "source": src_nm})
        offset += nb
    print(f"✅ DSpark plan: {len(items)}/78 tensors mapped (0 unused), total {offset / 1e9:.2f} GB")
    if dry_run:
        return

    t0 = time.monotonic()
    with open(out_path, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(struct.pack("ii", DSPARK_MAGIC, header_size))
        f.write(header_data)
        for (nm, lay, typ, shp, src_nm, prod), m in zip(items, manifest["tensors"]):
            assert f.tell() == m["offset"]
            n = 0
            for ch in prod():
                f.write(ch)
                n += len(ch)
            assert n == m["bytes"], (nm, n, m["bytes"])
    with open(out_path + ".json", "w") as f:
        json.dump(manifest, f, indent=1)
    dt = time.monotonic() - t0
    print(f"✅ Wrote {out_path} ({offset / 1e9:.2f} GB) in {dt:.1f}s ({offset / (dt * 1e6):.0f} MB/s)")

if __name__ == "__main__":
    main()
