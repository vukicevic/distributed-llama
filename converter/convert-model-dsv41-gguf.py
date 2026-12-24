"""DeepSeek-V4.1-Flash (llama.cpp "deepseek41" multi-shard GGUF) -> distributed-llama .m & .t

Usage:
  python3 convert-model-dsv41-gguf.py <shard1-or-dir> <name> [--dry-run] [--non-expert-q40] [--export-tokenizer <out.t>]
  python3 convert-model-dsv41-gguf.py <shard1.gguf> --export-tokenizer <out.t>

Native lossless layout:
  - Routed MoE experts (ffn_{gate,up,down}_exps): MXFP4 copied byte-for-byte (17 B / 32 vals).
  - Non-expert matmuls & token_embd: Q8_0 copied byte-for-byte (or Q4_0 with --non-expert-q40).
  - Norms, mHC mixers (hc_{attn,ffn}_{fn,base,scale}), router (ffn_gate_inp, exp_probs_b),
    engram_gate, attn_sinks: F32.
  - Engram embedding table (per_layer_token_embd.weight, ~209 GB in shard 8): NOT copied into .m;
    kept external and referenced by shard filename + tensor data offset in the manifest JSON so
    root node 0 reads only the 48 active rows/token via pread.
"""
import glob
import json
import os
import re
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llm/src/llama.cpp/gguf-py")))
from gguf import GGUFReader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util

def _load_tokenizer_writer():
    spec = importlib.util.spec_from_file_location(
        "tokenizer_writer",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer-writer.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

HEADER_MAGIC = 0xA00ABD0
ARCH_DSV41_MOE = 0xABD001
F32, F16, Q40, Q80, MXFP4, I32, I64 = 0, 1, 2, 3, 4, 99, 100
TYPE_NAMES = {F32: "f32", F16: "f16", Q40: "q40", Q80: "q80", MXFP4: "mxfp4", I32: "i32", I64: "i64"}

Q40_BLOCK = 18
Q80_BLOCK = 34
MXFP4_BLOCK = 17

HEADER_KEYS = {k: i for i, k in enumerate([
    "version", "arch_type", "dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "max_seq_len",
    "rope_theta", "compress_rope_theta", "rope_orig_ctx", "rope_yarn_factor", "rope_yarn_beta_fast", "rope_yarn_beta_slow",
    "weights_float_type", "expert_float_type",
    "head_dim", "rotary_dim", "q_lora_rank", "o_lora_rank", "o_groups", "sliding_window",
    "n_experts", "n_active_experts", "moe_hidden_dim", "shared_hidden_dim",
    "routed_scale_x1000", "swiglu_limit_x1000",
    "hc_count", "hc_sinkhorn_iters",
    "engram_n_layers", "engram_layer_0", "engram_layer_1", "engram_ngram_size", "engram_heads_per_ngram",
    "engram_head_dim", "engram_n_rows", "engram_pad_id",
    "indexer_n_heads", "indexer_head_dim", "indexer_top_k",
    "cand_src_layer", "cand_topk_blocks", "cand_block_size",
])}

_KVALUES_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def unicode_to_bytes():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def discover_shards(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.gguf")))
        if not files:
            raise FileNotFoundError(f"No .gguf files in {path}")
        return files
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if m:
        prefix, _, total_s = m.groups()
        total = int(total_s)
        shards = [f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
        existing = [s for s in shards if os.path.exists(s)]
        return existing
    return [path]


class MultiShardSource:
    def __init__(self, path, require_all=True):
        self.paths = discover_shards(path)
        self.readers = []
        self.tensors = {}
        self.tensor_shard = {}
        for p in self.paths:
            r = GGUFReader(p)
            self.readers.append((p, r))
            for t in r.tensors:
                self.tensors[t.name] = t
                self.tensor_shard[t.name] = (p, r)
        self.meta = self.readers[0][1]
        expected_count = self.kv("split.count", 1)
        if require_all and len(self.paths) < expected_count:
            raise RuntimeError(f"Found {len(self.paths)}/{expected_count} GGUF shards in {os.path.dirname(self.paths[0])}")

    def kv(self, key, default=None):
        f = self.meta.fields.get(key)
        return default if f is None else f.contents()

    def tensor(self, name):
        if name not in self.tensors:
            raise KeyError(f"Missing tensor: {name}")
        return self.tensors[name]

    def tensor_file_info(self, name):
        t = self.tensor(name)
        p, r = self.tensor_shard[name]
        return {
            "shard": os.path.basename(p),
            "shard_path": os.path.abspath(p),
            "data_offset": int(t.data_offset),
            "n_bytes": int(t.n_bytes),
            "type": t.tensor_type.name,
            "shape": [int(x) for x in t.shape],
        }


def e8m0_to_f32_half(e_arr):
    e = e_arr.astype(np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23))
    return bits.view(np.float32)


def dequant_to_f32(t):
    name = t.tensor_type.name
    d = np.asarray(t.data)
    if name == "F32":
        return d.astype(np.float32, copy=False).reshape(-1)
    if name == "F16":
        return d.astype(np.float32).reshape(-1)
    if name == "BF16":
        return (d.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if name == "Q8_0":
        b = d.reshape(-1, Q80_BLOCK)
        scale = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:].view(np.int8).astype(np.float32)
        return (qs * scale).reshape(-1)
    if name == "Q4_0":
        b = d.reshape(-1, Q40_BLOCK)
        scale = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        vals = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.float32) - 8.0
        return (vals * scale).reshape(-1)
    if name == "MXFP4":
        b = d.reshape(-1, MXFP4_BLOCK)
        scale = e8m0_to_f32_half(b[:, 0])[:, None]
        qs = b[:, 1:]
        lo = _KVALUES_MXFP4[qs & 0x0F]
        hi = _KVALUES_MXFP4[qs >> 4]
        return (np.concatenate([lo, hi], axis=1) * scale).reshape(-1)
    raise ValueError(f"{t.name}: unsupported tensor type {name}")


def quantize_f32_to_q40_chunk(arr_f32):
    # arr_f32: (n_blocks, 32) float32 -> raw Q4_0 uint8 bytes
    x = arr_f32.reshape(-1, 32)
    idx = np.argmax(np.abs(x), axis=1)
    maxv = x[np.arange(x.shape[0]), idx]
    d = maxv / -8.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0).astype(np.float32)[:, None]
    q = np.clip(np.floor(x * inv_d + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    out = np.empty((x.shape[0], Q40_BLOCK), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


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


def raw_rows_chunks(t, expected_type, expected_shape_gguf, chunk_bytes=64 * 1024 * 1024):
    if t.tensor_type.name != expected_type:
        raise ValueError(f"{t.name}: expected {expected_type}, got {t.tensor_type.name}")
    got_shape = tuple(int(x) for x in t.shape)
    if got_shape != tuple(expected_shape_gguf):
        raise ValueError(f"{t.name}: expected GGUF shape {expected_shape_gguf}, got {got_shape}")
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    for pos in range(0, raw.size, chunk_bytes):
        yield raw[pos : pos + chunk_bytes].tobytes()


def export_tokenizer(src, out_path):
    tw = _load_tokenizer_writer()
    toks = src.kv("tokenizer.ggml.tokens")
    ttyp = src.kv("tokenizer.ggml.token_type")
    bos_id = src.kv("tokenizer.ggml.bos_token_id")
    eos_id = src.kv("tokenizer.ggml.eos_token_id")
    add_bos = bool(src.kv("tokenizer.ggml.add_bos_token", False))
    chat_tpl = src.kv("tokenizer.chat_template")

    utb = unicode_to_bytes()
    n_toks = len(toks)
    # Regular vocab ends right before the trailing special/control block (128000 for DeepSeek-V4.1)
    regular_vocab = n_toks
    for i in range(n_toks - 1, -1, -1):
        if ttyp[i] == 1:
            regular_vocab = i + 1
            break

    token_bytes_list = []
    scores = []
    for i, s in enumerate(toks):
        if ttyp[i] == 1:
            b = bytearray()
            for ch in s:
                if ch in utb:
                    b.append(utb[ch])
                else:
                    b.extend(ch.encode("utf-8"))
            token_bytes_list.append(bytes(b))
        else:
            token_bytes_list.append(s.encode("utf-8"))
        scores.append(-float(i))

    eos_tokens = [int(eos_id)] if eos_id is not None else []
    chat_bytes = chat_tpl.encode("utf-8") if chat_tpl else None
    with open(out_path, "wb") as f:
        tw.writeTokenizer(f, token_bytes_list, scores, chat_bytes, int(bos_id), add_bos, eos_tokens, regular_vocab)
    print(f"✅ Tokenizer written to {out_path} ({n_toks} tokens, regular_vocab={regular_vocab}, bos={bos_id}, eos={eos_tokens})")


class Plan:
    def __init__(self, src, weight_type=Q80):
        self.src = src
        self.weight_type = weight_type
        self.items = []
        self.header = {}
        self.parts = {}
        self.external = {}

    def add_f32(self, name, layer, source, shape):
        t = self.src.tensor(source)
        expected = int(np.prod(shape))
        got = int(np.prod([int(x) for x in t.shape]))
        if got != expected:
            raise ValueError(f"{name} ({source}): expected {expected} elems {shape}, got {got} ({list(map(int, t.shape))})")
        def produce():
            yield np.ascontiguousarray(dequant_to_f32(t), dtype=np.float32).tobytes()
        self.items.append((name, layer, F32, shape, source, produce))

    def add_i32(self, name, layer, values, source):
        arr = np.asarray(values, dtype=np.int32)
        self.items.append((name, layer, I32, (arr.size,), source, lambda a=arr: (yield a.tobytes())))

    def add_i64(self, name, layer, values, source):
        arr = np.asarray(values, dtype=np.int64)
        self.items.append((name, layer, I64, (arr.size,), source, lambda a=arr: (yield a.tobytes())))

    def add_weight(self, name, layer, source, shape_row_major, gguf_shape):
        """Non-expert matmul/embedding weight in self.weight_type (Q80 lossless copy or Q40 requant)."""
        t = self.src.tensor(source)
        got = tuple(int(x) for x in t.shape)
        if got != tuple(gguf_shape):
            raise ValueError(f"{name} ({source}): expected GGUF shape {gguf_shape}, got {got}")
        wt = self.weight_type
        if wt == Q80 and t.tensor_type.name == "Q8_0":
            produce = lambda t=t, gs=gguf_shape: raw_rows_chunks(t, "Q8_0", gs)
        elif wt == Q40 and t.tensor_type.name == "Q4_0":
            produce = lambda t=t, gs=gguf_shape: raw_rows_chunks(t, "Q4_0", gs)
        else:
            def produce(t=t, wt=wt):
                f = dequant_to_f32(t)
                chunk_elems = 32 * 65536
                for pos in range(0, f.size, chunk_elems):
                    sub = f[pos : pos + chunk_elems]
                    yield quantize_f32_to_q40_chunk(sub) if wt == Q40 else quantize_f32_to_q80_chunk(sub)
        self.items.append((name, layer, wt, shape_row_major, source, produce))

    def add_mxfp4(self, name, layer, source, shape_row_major, gguf_shape):
        t = self.src.tensor(source)
        produce = lambda t=t, gs=gguf_shape: raw_rows_chunks(t, "MXFP4", gs)
        self.items.append((name, layer, MXFP4, shape_row_major, source, produce))


def build_plan(src, non_expert_q40=False):
    A = "deepseek41."
    kv = src.kv
    dim = int(kv(A + "embedding_length"))
    n_layers = int(kv(A + "block_count"))
    n_heads = int(kv(A + "attention.head_count"))
    n_kv_heads = int(kv(A + "attention.head_count_kv"))
    head_dim = int(kv(A + "attention.key_length"))
    rotary_dim = int(kv(A + "rope.dimension_count"))
    q_lora_rank = int(kv(A + "attention.q_lora_rank"))
    o_lora_rank = int(kv(A + "attention.output_lora_rank"))
    o_groups = int(kv(A + "attention.output_group_count"))
    swa = int(kv(A + "attention.sliding_window"))
    n_experts = int(kv(A + "expert_count"))
    n_active = int(kv(A + "expert_used_count"))
    ff_exp = int(kv(A + "expert_feed_forward_length"))
    n_shared = int(kv(A + "expert_shared_count"))
    ff_sh = ff_exp * n_shared
    hc = int(kv(A + "hyper_connection.count"))
    hc_dim = hc * dim
    hc_mix_dim = (2 + hc) * hc
    hc_sinkhorn = int(kv(A + "hyper_connection.sinkhorn_iterations"))
    vocab = len(kv("tokenizer.ggml.tokens"))

    ple_layers = [int(x) for x in kv(A + "ple.layers", [])]
    ple_ngram = int(kv(A + "ple.ngram_size", 4))
    ple_hpn = int(kv(A + "ple.heads_per_ngram", 8))
    ple_head_dim = int(kv(A + "embedding_length_per_layer_input", 256))
    ple_n_heads = (ple_ngram - 1) * ple_hpn
    engram_pad_id = int(kv(A + "engram.pad_token_id", 2))
    engram_token_map = [int(x) for x in kv(A + "engram.token_map")]

    idx_n_heads = int(kv(A + "attention.indexer.head_count"))
    idx_head_dim = int(kv(A + "attention.indexer.key_length"))
    idx_top_k = int(kv(A + "attention.indexer.top_k"))
    kv_src_layers = set(int(x) for x in kv(A + "attention.kv_source_layers"))
    idx_src_layers = set(int(x) for x in kv(A + "attention.indexer.source_layers"))
    compress_ratios = [int(x) for x in kv(A + "attention.compress_ratios")][:n_layers]
    cand_src = int(kv(A + "attention.indexer.candidate_source_layer", -1))
    cand_topk_blocks = int(kv(A + "attention.indexer.candidate_top_k_blocks", 0))
    cand_block_size = int(kv(A + "attention.indexer.candidate_block_size", 0))

    engram_info = src.tensor_file_info("per_layer_token_embd.weight")
    engram_n_rows = int(engram_info["shape"][1])

    wt = Q40 if non_expert_q40 else Q80
    p = Plan(src, weight_type=wt)
    p.external["engram_table"] = engram_info
    p.header = {
        "version": 1,
        "arch_type": ARCH_DSV41_MOE,
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "vocab_size": vocab,
        "max_seq_len": int(kv(A + "context_length")),
        "rope_theta": int(round(float(kv(A + "rope.freq_base")))),
        "compress_rope_theta": int(round(float(kv(A + "attention.compress_rope_freq_base")))),
        "rope_orig_ctx": int(kv(A + "rope.scaling.original_context_length")),
        "rope_yarn_factor": int(round(float(kv(A + "rope.scaling.factor")))),
        "rope_yarn_beta_fast": int(round(float(kv(A + "rope.scaling.yarn_beta_fast")))),
        "rope_yarn_beta_slow": int(round(float(kv(A + "rope.scaling.yarn_beta_slow")))),
        "weights_float_type": wt,
        "expert_float_type": MXFP4,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "q_lora_rank": q_lora_rank,
        "o_lora_rank": o_lora_rank,
        "o_groups": o_groups,
        "sliding_window": swa,
        "n_experts": n_experts,
        "n_active_experts": n_active,
        "moe_hidden_dim": ff_exp,
        "shared_hidden_dim": ff_sh,
        "routed_scale_x1000": int(round(float(kv(A + "expert_weights_scale")) * 1000.0)),
        "swiglu_limit_x1000": int(round(float(kv(A + "swiglu_clamp_exp")[0]) * 1000.0)),
        "hc_count": hc,
        "hc_sinkhorn_iters": hc_sinkhorn,
        "engram_n_layers": len(ple_layers),
        "engram_layer_0": ple_layers[0] if len(ple_layers) > 0 else -1,
        "engram_layer_1": ple_layers[1] if len(ple_layers) > 1 else -1,
        "engram_ngram_size": ple_ngram,
        "engram_heads_per_ngram": ple_hpn,
        "engram_head_dim": ple_head_dim,
        "engram_n_rows": engram_n_rows,
        "engram_pad_id": engram_pad_id,
        "indexer_n_heads": idx_n_heads,
        "indexer_head_dim": idx_head_dim,
        "indexer_top_k": idx_top_k,
        "cand_src_layer": cand_src,
        "cand_topk_blocks": cand_topk_blocks,
        "cand_block_size": cand_block_size,
    }

    # --- main part ---
    p.add_weight("embedding", 0, "token_embd.weight", (vocab, dim), (dim, vocab))

    # Engram hash tables & token map (small metadata stored in .m; 209 GB table stays external)
    mults = [int(x) for x in kv(A + "ple.layer_multipliers")]
    offs = [int(x) for x in kv(A + "ple.head_offsets")]
    primes = [int(x) for x in kv(A + "ple.head_vocab_sizes")]
    hash_vals = mults + offs + primes
    p.add_i64("engram_hash_data", 0, hash_vals, "kv: ple.layer_multipliers + head_offsets + head_vocab_sizes")
    p.add_i32("engram_token_map", 0, engram_token_map, "kv: engram.token_map")
    p.add_i32("compress_ratios", 0, compress_ratios, "kv: attention.compress_ratios")

    engram_set = set(ple_layers)
    group_in = (n_heads // o_groups) * head_dim  # 8 * 512 = 4096

    for il in range(n_layers):
        b = f"blk.{il}"
        if il in engram_set:
            p.add_weight("block_engram_kv", il, f"{b}.engram_kv.weight",
                         (dim * (hc + 1), ple_n_heads * ple_head_dim),
                         (ple_n_heads * ple_head_dim, dim * (hc + 1)))
            p.add_f32("block_engram_gate", il, f"{b}.engram_gate.weight", (hc, dim))

        # Attention mHC
        p.add_f32("block_hc_attn_fn", il, f"{b}.hc_attn_fn.weight", (hc_mix_dim, hc_dim))
        p.add_f32("block_hc_attn_base", il, f"{b}.hc_attn_base.weight", (hc_mix_dim,))
        p.add_f32("block_hc_attn_scale", il, f"{b}.hc_attn_scale.weight", (3,))

        # Attention (SWA-128 + Q/KV/O-LoRA + sinks)
        p.add_f32("block_attn_norm", il, f"{b}.attn_norm.weight", (dim,))
        p.add_weight("block_wq_a", il, f"{b}.attn_q_a.weight", (q_lora_rank, dim), (dim, q_lora_rank))
        p.add_f32("block_attn_q_a_norm", il, f"{b}.attn_q_a_norm.weight", (q_lora_rank,))
        p.add_weight("block_wq_b", il, f"{b}.attn_q_b.weight", (n_heads * head_dim, q_lora_rank), (q_lora_rank, n_heads * head_dim))
        p.add_weight("block_wkv", il, f"{b}.attn_kv.weight", (head_dim, dim), (dim, head_dim))
        p.add_f32("block_attn_kv_norm", il, f"{b}.attn_kv_a_norm.weight", (head_dim,))
        p.add_f32("block_attn_sinks", il, f"{b}.attn_sinks.weight", (n_heads,))
        # wo_a GGUF shape: (group_in=4096, o_lora_rank=1024, o_groups=8) -> contiguous by group!
        p.add_weight("block_wo_a", il, f"{b}.attn_output_a.weight", (o_groups, o_lora_rank, group_in), (group_in, o_groups * o_lora_rank))
        p.add_weight("block_wo_b", il, f"{b}.attn_output_b.weight", (dim, o_groups * o_lora_rank), (o_groups * o_lora_rank, dim))

        # FFN mHC
        p.add_f32("block_hc_ffn_fn", il, f"{b}.hc_ffn_fn.weight", (hc_mix_dim, hc_dim))
        p.add_f32("block_hc_ffn_base", il, f"{b}.hc_ffn_base.weight", (hc_mix_dim,))
        p.add_f32("block_hc_ffn_scale", il, f"{b}.hc_ffn_scale.weight", (3,))

        # FFN / MoE
        p.add_f32("block_ffn_norm", il, f"{b}.ffn_norm.weight", (dim,))
        p.add_f32("block_moe_gate", il, f"{b}.ffn_gate_inp.weight", (n_experts, dim))
        p.add_f32("block_moe_bias", il, f"{b}.exp_probs_b.bias", (n_experts,))
        p.add_mxfp4("block_moe_w1", il, f"{b}.ffn_gate_exps.weight", (n_experts, ff_exp, dim), (dim, ff_exp, n_experts))
        p.add_mxfp4("block_moe_w3", il, f"{b}.ffn_up_exps.weight", (n_experts, ff_exp, dim), (dim, ff_exp, n_experts))
        p.add_mxfp4("block_moe_w2", il, f"{b}.ffn_down_exps.weight", (n_experts, dim, ff_exp), (ff_exp, dim, n_experts))
        p.add_weight("block_sh_w1", il, f"{b}.ffn_gate_shexp.weight", (ff_sh, dim), (dim, ff_sh))
        p.add_weight("block_sh_w3", il, f"{b}.ffn_up_shexp.weight", (ff_sh, dim), (dim, ff_sh))
        p.add_weight("block_sh_w2", il, f"{b}.ffn_down_shexp.weight", (dim, ff_sh), (ff_sh, dim))

    p.add_f32("final_norm", 0, "output_norm.weight", (dim,))
    p.add_weight("final_logits", 0, "output.weight", (vocab, dim), (dim, vocab))
    main_end = len(p.items)

    # --- trailing part: CSA2 / HCA compressor + indexer weights (Phase 3 long context) ---
    for il in range(n_layers):
        b = f"blk.{il}"
        if il in kv_src_layers:
            p.add_weight("block_comp_wkv", il, f"{b}.attn_compressor_kv.weight", (head_dim, dim), (dim, head_dim))
            p.add_f32("block_comp_norm", il, f"{b}.attn_compressor_norm.weight", (head_dim,))
            if compress_ratios[il] > 1:
                p.add_weight("block_comp_wgate", il, f"{b}.attn_compressor_gate.weight", (head_dim, dim), (dim, head_dim))
            p.add_weight("block_idx_k", il, f"{b}.indexer.attn_k.weight", (idx_head_dim, head_dim), (head_dim, idx_head_dim))
            p.add_f32("block_idx_k_norm", il, f"{b}.indexer.k_norm.weight", (idx_head_dim,))
        if il in idx_src_layers:
            p.add_weight("block_idx_q_b", il, f"{b}.indexer.attn_q_b.weight", (idx_n_heads * idx_head_dim, q_lora_rank), (q_lora_rank, idx_n_heads * idx_head_dim))
            p.add_f32("block_idx_proj", il, f"{b}.indexer.proj.weight", (idx_n_heads, dim))

    p.parts = {"main": main_end, "csa": len(p.items)}
    return p


def n_bytes_of(typ, shape):
    n = int(np.prod(shape))
    if typ == F32: return n * 4
    if typ == F16: return n * 2
    if typ == I32: return n * 4
    if typ == I64: return n * 8
    if typ == Q40: return (n // 32) * Q40_BLOCK
    if typ == Q80: return (n // 32) * Q80_BLOCK
    if typ == MXFP4: return (n // 32) * MXFP4_BLOCK
    raise ValueError(typ)


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    path = args[0]
    tok_out = None
    if "--export-tokenizer" in args:
        idx = args.index("--export-tokenizer")
        tok_out = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    dry_run = "--dry-run" in args
    non_expert_q40 = "--non-expert-q40" in args
    pos_args = [a for a in args if not a.startswith("--")]

    if tok_out and len(pos_args) == 1:
        src = MultiShardSource(path, require_all=False)
        export_tokenizer(src, tok_out)
        return

    if len(pos_args) < 2:
        print(__doc__)
        sys.exit(1)

    name = pos_args[1]
    src = MultiShardSource(path, require_all=True)
    if tok_out:
        export_tokenizer(src, tok_out)

    p = build_plan(src, non_expert_q40=non_expert_q40)
    for k, v in p.header.items():
        print(f"🎓 {k}: {v}")

    header_data = b"".join(struct.pack("ii", HEADER_KEYS[k], int(v)) for k, v in p.header.items())
    header_size = 8 + len(header_data)
    offset = header_size
    manifest = {
        "source": os.path.basename(path),
        "header": p.header,
        "header_size": header_size,
        "external": p.external,
        "parts": {},
        "tensors": [],
    }
    for i, (tname, layer, typ, shape, source, _) in enumerate(p.items):
        nb = n_bytes_of(typ, shape)
        manifest["tensors"].append({
            "index": i, "name": tname, "layer": layer, "type": TYPE_NAMES[typ],
            "shape": list(map(int, shape)), "offset": offset, "bytes": nb, "source": source,
        })
        offset += nb
    for part, end in p.parts.items():
        manifest["parts"][part] = {
            "end_index": end,
            "end_offset": manifest["tensors"][end - 1]["offset"] + manifest["tensors"][end - 1]["bytes"],
        }
    print(f"✅ {len(p.items)} tensors, {offset / 1e9:.2f} GB; main part ends at {manifest['parts']['main']['end_offset'] / 1e9:.2f} GB")
    print(f"   external engram table: {p.external['engram_table']['shard']} @ offset {p.external['engram_table']['data_offset']} ({p.external['engram_table']['n_bytes'] / 1e9:.2f} GB)")

    suffix = "mxfp4_q40" if non_expert_q40 else "mxfp4_q80"
    out = f"dllama_model_{name}_{suffix}.m"
    if dry_run:
        return

    t0 = time.monotonic()
    last_log_gb = -1
    total_gb = offset / 1e9
    with open(out, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(struct.pack("ii", HEADER_MAGIC, header_size))
        f.write(header_data)
        for idx, ((tname, layer, typ, shape, source, produce), m) in enumerate(zip(p.items, manifest["tensors"])):
            assert f.tell() == m["offset"], (tname, f.tell(), m["offset"])
            n = 0
            for chunk in produce():
                f.write(chunk)
                n += len(chunk)
            if n != m["bytes"]:
                raise RuntimeError(f"{tname} layer {layer}: wrote {n} bytes, expected {m['bytes']}")
            cur_gb = int((m["offset"] + n) // 10_000_000_000)
            if cur_gb > last_log_gb or idx + 1 == len(p.items):
                last_log_gb = cur_gb
                done_gb = (m["offset"] + n) / 1e9
                dt = max(0.1, time.monotonic() - t0)
                mbs = done_gb * 1000.0 / dt
                eta = (total_gb - done_gb) * 1000.0 / mbs if mbs > 0.1 else 0.0
                print(f"[{time.strftime('%H:%M:%S')}] {done_gb:6.2f}/{total_gb:.2f} GB ({100*done_gb/total_gb:5.1f}%) | L{layer:02d} {tname} | {mbs:6.1f} MB/s | ETA {eta:5.0f}s", flush=True)
    with open(out + ".json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"✅ {out} created")


if __name__ == "__main__":
    main()
