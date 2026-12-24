#!/usr/bin/env python3
"""Extract DeepSeek-V4.1 DSA (Compressed KV + Indexer) 35 sideband tensors from GGUF shards -> dllama .m

Usage:
  python3 convert-dsa-dsv41-gguf.py <gguf_dir> <out.m>
"""
import glob
import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llm/src/llama.cpp/gguf-py")))
from gguf import GGUFReader

DSA_MAGIC = 0xA00ABD2
F32, F16, Q40, Q80, MXFP4 = 0, 1, 2, 3, 4
Q80_BLOCK = 34

HEADER_KEYS = {k: i for i, k in enumerate([
    "version", "dim", "n_layers", "head_dim", "q_lora_rank", "rotary_dim",
    "index_n_heads", "index_head_dim", "index_topk",
    "candidate_source_layer", "candidate_topk_blocks", "candidate_block_size",
    "n_kv_sources", "n_idx_sources", "weight_float_type",
])}

def bf16_to_f32(t):
    nm = t.tensor_type.name
    d = np.asarray(t.data)
    if nm == "F32":
        return d.astype(np.float32, copy=False).reshape(-1)
    if nm == "F16":
        return d.astype(np.float32).reshape(-1)
    if nm == "BF16":
        return (d.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"{t.name}: unexpected type {nm}")

def f32_to_q80_bytes(arr_f32):
    x = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0).astype(np.float32)[:, None]
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], Q80_BLOCK), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()

def main():
    if len(sys.argv) < 3:
        print("Usage: convert-dsa-dsv41-gguf.py <gguf_dir> <out.m>")
        sys.exit(1)
    gguf_dir, out_path = sys.argv[1], sys.argv[2]
    shards = sorted(glob.glob(os.path.join(gguf_dir, "**", "*-of-00009.gguf"), recursive=True))
    if not shards:
        shards = sorted(glob.glob(os.path.join(gguf_dir, "*.gguf")))
    assert shards, f"No GGUF shards found under {gguf_dir}"

    r0 = GGUFReader(shards[0])
    def gf(k, default=None):
        return r0.fields[k].contents() if k in r0.fields else default

    dim = int(gf("deepseek41.embedding_length"))
    n_layers = int(gf("deepseek41.block_count"))
    head_dim = int(gf("deepseek41.attention.key_length"))
    q_lora = int(gf("deepseek41.attention.q_lora_rank"))
    rotary_dim = int(gf("deepseek41.rope.dimension_count"))
    idx_heads = int(gf("deepseek41.attention.indexer.head_count"))
    idx_hdim = int(gf("deepseek41.attention.indexer.key_length"))
    idx_topk = int(gf("deepseek41.attention.indexer.top_k"))
    cand_src = int(gf("deepseek41.attention.indexer.candidate_source_layer"))
    cand_blocks = int(gf("deepseek41.attention.indexer.candidate_top_k_blocks"))
    cand_bsz = int(gf("deepseek41.attention.indexer.candidate_block_size"))
    comp_ratios = [int(x) for x in gf("deepseek41.attention.compress_ratios")][:n_layers]
    kv_sources = [int(x) for x in gf("deepseek41.attention.kv_source_layers")]
    idx_sources = [int(x) for x in gf("deepseek41.attention.indexer.source_layers")]

    # Gather all compressor/indexer tensors across all shards
    tmap = {}
    for fn in shards:
        rr = GGUFReader(fn)
        for t in rr.tensors:
            if "compressor" in t.name or "indexer" in t.name:
                tmap[t.name] = t

    header_vals = {
        "version": 1,
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": head_dim,
        "q_lora_rank": q_lora,
        "rotary_dim": rotary_dim,
        "index_n_heads": idx_heads,
        "index_head_dim": idx_hdim,
        "index_topk": idx_topk,
        "candidate_source_layer": cand_src,
        "candidate_topk_blocks": cand_blocks,
        "candidate_block_size": cand_bsz,
        "n_kv_sources": len(kv_sources),
        "n_idx_sources": len(idx_sources),
        "weight_float_type": Q80,
    }
    kv_pairs = [(HEADER_KEYS[k], int(v)) for k, v in header_vals.items()]
    header_size = 8 + len(kv_pairs) * 8

    plan = []
    used = set()
    def add_t(name, layer, src, to_q80, expected_gguf_shape):
        assert src in tmap, f"Missing GGUF tensor: {src}"
        t = tmap[src]
        got = tuple(int(x) for x in t.shape)
        assert got == tuple(expected_gguf_shape), f"{src}: expected {expected_gguf_shape}, got {got}"
        used.add(src)
        plan.append((name, layer, src, to_q80, t))

    for il in range(n_layers):
        if il in kv_sources:
            add_t("dsa_comp_kv", il, f"blk.{il}.attn_compressor_kv.weight", True, (dim, head_dim))
            if comp_ratios[il] > 1:
                add_t("dsa_comp_gate", il, f"blk.{il}.attn_compressor_gate.weight", True, (dim, head_dim))
            add_t("dsa_comp_norm", il, f"blk.{il}.attn_compressor_norm.weight", False, (head_dim,))
            add_t("dsa_idx_k", il, f"blk.{il}.indexer.attn_k.weight", True, (head_dim, idx_hdim))
            add_t("dsa_idx_k_norm", il, f"blk.{il}.indexer.k_norm.weight", False, (idx_hdim,))
        if il in idx_sources:
            add_t("dsa_idx_qb", il, f"blk.{il}.indexer.attn_q_b.weight", True, (q_lora, idx_heads * idx_hdim))
            add_t("dsa_idx_proj", il, f"blk.{il}.indexer.proj.weight", True, (dim, idx_heads))

    unused = sorted(set(tmap.keys()) - used)
    assert not unused, f"Unused DSA tensors: {unused}"

    t0 = time.time()
    manifest = {"header": header_vals, "kv_sources": kv_sources, "idx_sources": idx_sources, "tensors": []}
    with open(out_path, "wb") as f:
        f.write(struct.pack("<ii", DSA_MAGIC, header_size))
        for k, v in kv_pairs:
            f.write(struct.pack("<ii", k, v))
        f.write(np.asarray(kv_sources, dtype=np.int32).tobytes())
        f.write(np.asarray(idx_sources, dtype=np.int32).tobytes())
        for idx, (name, layer, src, to_q80, t) in enumerate(plan):
            off = f.tell()
            arr = bf16_to_f32(t)
            raw = f32_to_q80_bytes(arr) if to_q80 else arr.astype(np.float32, copy=False).tobytes()
            f.write(raw)
            manifest["tensors"].append({
                "index": idx, "name": name, "layer": layer, "source": src,
                "type": "q80" if to_q80 else "f32", "offset": off, "bytes": len(raw),
            })
        total_bytes = f.tell()
    with open(out_path + ".json", "w") as jf:
        json.dump(manifest, jf, indent=1)
    print(f"✅ Wrote {out_path} ({total_bytes / 1e6:.2f} MB, {len(plan)}/{len(tmap)} tensors, 0 unused) in {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
