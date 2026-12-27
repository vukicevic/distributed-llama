#!/usr/bin/env python3
"""Qwen3.5-MoE (llama.cpp "qwen35moe" GGUF, Q8_0 or Q4_0) -> distributed-llama .m

Usage:
  python3 converter/convert-model-qwen35-moe-gguf.py <model.gguf> <output.m> [--expert-type q40|q80] [--dry-run]

For Qwen3.5-397B-A17B-Q8_0.gguf (421.5 GB):
  - Dense weights (embedding, attention, Gated DeltaNet, shared expert, lm_head) are copied
    byte-for-byte in Q8_0 (~11 GB total -> near-FP8 precision).
  - Routed MoE experts (512 experts x 60 layers = 386.5B params) are converted from Q8_0 -> Q4_0
    (~217 GB total, using a fast OpenMP C helper compiled on the fly with gcc -O3 -fopenmp,
    or pure NumPy fallback), yielding a ~228 GB .m file (~28.5 GB/socket across 8 sockets).

Key GGUF->dllama transforms verified against live Qwen3.5-397B-A17B GGUF:
  1. Full attention attn_q.weight interleaves [q, gate] per head -> split into block_matmul_q + block_matmul_gate.
  2. Gated DeltaNet value heads in GGUF are tiled ([G0_v0, G1_v0, ...]) -> untiled back to grouped order
     matching distributed-llama's gatedDeltaNet_F32 (keyHead = valueHead // rep).
  3. GGUF ssm_a stores -exp(A_log) -> converted via log(-ssm_a) to A_log.
  4. GGUF norm weights already have (1 + w) folded -> QWEN35_MOE uses plain OP_RMS_NORM.
"""
import argparse, ctypes, json, os, shutil, struct, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.environ.get('GGUF_PY', os.path.expanduser('~/llm/src/llama.cpp/gguf-py')))
from gguf import GGUFReader

HEADER_MAGIC = 0xA00ABCE
ARCH_QWEN35_MOE = 0xABCE03
F32, F16, Q40, Q80 = 0, 1, 2, 3
Q40_BLOCK = 18  # f16 scale + 16 nibble bytes (32 values)
Q80_BLOCK = 34  # f16 scale + 32 int8 bytes   (32 values)

HEADER_KEYS = {
    'version': 0,
    'arch_type': 1,
    'dim': 2,
    'hidden_dim': 3,
    'n_layers': 4,
    'n_heads': 5,
    'n_kv_heads': 6,
    'vocab_size': 7,
    'max_seq_len': 8,
    'rope_theta': 9,
    'weights_float_type': 10,
    'head_dim': 11,
    'rotary_dim': 12,
    'norm_epsilon': 13,
    'full_attention_interval': 14,
    'linear_conv_kernel_dim': 15,
    'linear_key_head_dim': 16,
    'linear_value_head_dim': 17,
    'linear_n_key_heads': 18,
    'linear_n_value_heads': 19,
    'expert_float_type': 20,
    'n_experts': 21,
    'n_active_experts': 22,
    'moe_hidden_dim': 23,
    'shared_hidden_dim': 24,
}

_C_Q80_TO_Q40_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) { f = sign; }
        else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t fp32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t round_bias = 0x00000FFFu + lsb;
    uint32_t h = (sign | ((uint32_t)exp << 10)) + ((mant + round_bias) >> 13);
    return (uint16_t)h;
}

void q80_to_q40(const uint8_t *src, uint8_t *dst, size_t n_blocks) {
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *sb = src + b * 34u;
        uint8_t *db = dst + b * 18u;
        uint16_t sh;
        memcpy(&sh, sb, 2u);
        const float d8 = fp16_to_fp32(sh);
        const int8_t *q8 = (const int8_t *)(sb + 2u);

        int max_abs_i = 0;
        int max_signed_i = 0;
        for (int i = 0; i < 32; i++) {
            int v = (int)q8[i];
            int av = v < 0 ? -v : v;
            if (av > max_abs_i) {
                max_abs_i = av;
                max_signed_i = v;
            }
        }
        const float amax = (float)max_signed_i * d8;
        const float d4 = amax / -8.0f;
        const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
        uint16_t d4h = fp32_to_fp16(d4);
        memcpy(db, &d4h, 2u);

        for (int j = 0; j < 16; j++) {
            float x0 = ((float)q8[j] * d8) * id4;
            float x1 = ((float)q8[j + 16] * d8) * id4;
            int xi0 = (int)floorf(x0 + 8.5f);
            int xi1 = (int)floorf(x1 + 8.5f);
            if (xi0 < 0) xi0 = 0; else if (xi0 > 15) xi0 = 15;
            if (xi1 < 0) xi1 = 0; else if (xi1 > 15) xi1 = 15;
            db[2 + j] = (uint8_t)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
        }
    }
}
"""

_C_LIB = None

def get_q80_to_q40_c():
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    gcc = shutil.which("gcc")
    if not gcc:
        _C_LIB = False
        return False
    td = tempfile.mkdtemp(prefix="q35_q80q40_")
    c_path = os.path.join(td, "q80q40.c")
    so_path = os.path.join(td, "libq80q40.so")
    with open(c_path, "w") as f:
        f.write(_C_Q80_TO_Q40_SRC)
    cmd = [gcc, "-O3", "-march=native", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"]
    if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        _C_LIB = False
        return False
    lib = ctypes.CDLL(so_path)
    lib.q80_to_q40.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q80_to_q40.restype = None
    _C_LIB = lib
    return lib

def convert_q80_bytes_to_q40(raw_u8: np.ndarray) -> np.ndarray:
    assert raw_u8.dtype == np.uint8 and raw_u8.size % Q80_BLOCK == 0
    raw_u8 = np.ascontiguousarray(raw_u8)
    n_blocks = raw_u8.size // Q80_BLOCK
    out = np.empty(n_blocks * Q40_BLOCK, dtype=np.uint8)
    lib = get_q80_to_q40_c()
    if lib:
        lib.q80_to_q40(raw_u8.ctypes.data, out.ctypes.data, n_blocks)
        return out
    # Vectorized NumPy fallback
    b = raw_u8.reshape(n_blocks, Q80_BLOCK)
    d8 = b[:, :2].copy().view(np.float16).astype(np.float32)
    q8 = b[:, 2:].view(np.int8).astype(np.float32)
    x = q8 * d8
    idx = np.argmax(np.abs(x), axis=1)
    amax = x[np.arange(n_blocks), idx]
    d4 = (amax / -8.0).astype(np.float32)
    id4 = np.where(d4 != 0.0, 1.0 / d4, 0.0).astype(np.float32)[:, None]
    q4 = np.clip(np.floor(x * id4 + 8.5), 0, 15).astype(np.uint8)
    out_b = out.reshape(n_blocks, Q40_BLOCK)
    out_b[:, :2] = d4.astype(np.float16).view(np.uint8)[:, None].reshape(n_blocks, 2)
    out_b[:, 2:] = (q4[:, :16] & 0x0F) | ((q4[:, 16:] & 0x0F) << 4)
    return out

def f32_data(t):
    name = t.tensor_type.name
    d = np.asarray(t.data)
    if name == 'F32':
        return d.astype(np.float32, copy=False).reshape(-1)
    if name == 'F16':
        return d.astype(np.float32).reshape(-1)
    if name == 'BF16':
        return (d.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise RuntimeError(f"{t.name}: unsupported float type {name}")

def parse_eps(eps: float) -> int:
    # Matches base-model-converter.py / nn-core.cpp convertNormEpsilon (1e-5 -> 5, 1e-6 -> 6)
    e = int(round(-np.log10(eps)))
    if abs(10.0 ** (-e) - eps) > 1e-9:
        raise RuntimeError(f"Unsupported norm epsilon {eps}")
    return e

def write_header(f, header: dict):
    pairs = []
    for k, v in header.items():
        pairs.append(HEADER_KEYS[k])
        pairs.append(int(v))
    header_size = (2 + len(pairs)) * 4
    f.write(struct.pack("<ii", HEADER_MAGIC, header_size))
    f.write(struct.pack(f"<{len(pairs)}i", *pairs))
    return header_size

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf_path", help="Path to qwen35moe GGUF (Q8_0 or Q4_0)")
    ap.add_argument("out_path", help="Output .m file path")
    ap.add_argument("--expert-type", choices=["q40", "q80"], default="q40",
                    help="Target quantization for routed MoE experts (default: q40)")
    ap.add_argument("--dry-run", action="store_true", help="Validate tensors & layout without writing")
    args = ap.parse_args()

    reader = GGUFReader(args.gguf_path)
    tmap = {t.name: t for t in reader.tensors}
    def kv(k, default=None):
        fld = reader.fields.get(k)
        return default if fld is None else fld.contents()
    def get_t(name):
        if name not in tmap:
            raise RuntimeError(f"Missing GGUF tensor: {name}")
        return tmap[name]

    arch = kv("general.architecture")
    if arch != "qwen35moe":
        raise RuntimeError(f"Expected general.architecture=qwen35moe, got {arch}")
    A = "qwen35moe."
    dim = int(kv(A + "embedding_length"))
    n_layers = int(kv(A + "block_count"))
    n_heads = int(kv(A + "attention.head_count"))
    n_kv_heads = int(kv(A + "attention.head_count_kv"))
    head_dim = int(kv(A + "attention.key_length"))
    rotary_dim = int(kv(A + "rope.dimension_count"))
    seq_len = int(kv(A + "context_length"))
    rope_theta = int(round(float(kv(A + "rope.freq_base"))))
    eps = parse_eps(float(kv(A + "attention.layer_norm_rms_epsilon")))
    interval = int(kv(A + "full_attention_interval"))
    conv_k = int(kv(A + "ssm.conv_kernel"))
    k_dim = int(kv(A + "ssm.state_size"))
    n_key_heads = int(kv(A + "ssm.group_count"))
    n_val_heads = int(kv(A + "ssm.time_step_rank"))
    lin_val = int(kv(A + "ssm.inner_size"))
    v_dim = lin_val // n_val_heads
    lin_key = n_key_heads * k_dim
    n_experts = int(kv(A + "expert_count"))
    n_active = int(kv(A + "expert_used_count"))
    moe_hidden = int(kv(A + "expert_feed_forward_length"))
    sh_hidden = int(kv(A + "expert_shared_feed_forward_length"))

    emb_t = get_t("token_embd.weight")
    vocab = int(emb_t.shape[1])
    src_wt_name = emb_t.tensor_type.name
    if src_wt_name == "Q8_0":
        wt, wt_block = Q80, Q80_BLOCK
    elif src_wt_name == "Q4_0":
        wt, wt_block = Q40, Q40_BLOCK
    else:
        raise RuntimeError(f"Unsupported dense tensor type {src_wt_name} (expected Q8_0 or Q4_0)")

    et = Q40 if args.expert_type == "q40" else Q80
    et_block = Q40_BLOCK if et == Q40 else Q80_BLOCK
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    header = {
        'version': 0,
        'arch_type': ARCH_QWEN35_MOE,
        'dim': dim,
        'hidden_dim': 0,
        'n_layers': n_layers,
        'n_heads': n_heads,
        'n_kv_heads': n_kv_heads,
        'vocab_size': vocab,
        'max_seq_len': seq_len,
        'rope_theta': rope_theta,
        'weights_float_type': wt,
        'head_dim': head_dim,
        'rotary_dim': rotary_dim,
        'norm_epsilon': eps,
        'full_attention_interval': interval,
        'linear_conv_kernel_dim': conv_k,
        'linear_key_head_dim': k_dim,
        'linear_value_head_dim': v_dim,
        'linear_n_key_heads': n_key_heads,
        'linear_n_value_heads': n_val_heads,
        'expert_float_type': et,
        'n_experts': n_experts,
        'n_active_experts': n_active,
        'moe_hidden_dim': moe_hidden,
        'shared_hidden_dim': sh_hidden,
    }

    # Precompute tiled->grouped value head permutation for llama.cpp GGUF
    rep = n_val_heads // n_key_heads
    val_heads = np.array([(j % rep) * n_key_heads + j // rep for j in range(n_val_heads)], dtype=np.int64)
    val_rows = (val_heads[:, None] * v_dim + np.arange(v_dim)[None, :]).reshape(-1)
    val_blocks = (val_heads[:, None] * (v_dim // 32) + np.arange(v_dim // 32)[None, :]).reshape(-1)
    q_gate_idx = np.arange(q_dim * 2, dtype=np.int64).reshape(n_heads, 2, head_dim)
    q_rows = q_gate_idx[:, 0, :].reshape(-1)
    gate_rows = q_gate_idx[:, 1, :].reshape(-1)

    def mat_rows(name, n_cols):
        t = get_t(name)
        if t.tensor_type.name != src_wt_name:
            raise RuntimeError(f"{name}: expected {src_wt_name}, got {t.tensor_type.name}")
        if int(t.shape[0]) != n_cols or n_cols % 32 != 0:
            raise RuntimeError(f"{name}: expected cols={n_cols}, got shape={list(map(int, t.shape))}")
        return np.asarray(t.data).reshape(-1, (n_cols // 32) * wt_block)

    manifest = []
    cur_off = [0]

    def record(name, layer, ftype, shape, nbytes):
        manifest.append({"name": name, "layer": layer, "type": ftype, "shape": list(shape), "offset": cur_off[0], "bytes": nbytes})
        cur_off[0] += nbytes

    def emit_bytes(out_f, name, layer, ftype, shape, buf_or_fn):
        if ftype == F32:
            nbytes = int(np.prod(shape)) * 4
        else:
            blk = Q80_BLOCK if ftype == Q80 else Q40_BLOCK
            nbytes = (int(np.prod(shape)) // 32) * blk
        record(name, layer, ftype, shape, nbytes)
        if args.dry_run:
            return
        data = buf_or_fn() if callable(buf_or_fn) else buf_or_fn
        raw = data.reshape(-1).view(np.uint8) if isinstance(data, np.ndarray) else data
        assert len(raw) == nbytes, f"{name} L{layer}: wrote {len(raw)} != expected {nbytes}"
        # Write in 64 MB chunks to avoid huge memory copies
        step = 64 << 20
        mv = memoryview(raw)
        for pos in range(0, len(mv), step):
            out_f.write(mv[pos:pos + step])

    def emit_dense(out_f, name, layer, src_name, n_rows, n_cols, row_start=None, row_end=None, row_index=None, col_block_index=None):
        def prod():
            rows = mat_rows(src_name, n_cols)
            if row_index is not None:
                sel = rows[row_index]
            elif row_start is not None:
                sel = rows[row_start:row_end]
            else:
                sel = rows
            assert sel.shape[0] == n_rows, f"{name}: got {sel.shape[0]} rows, expected {n_rows}"
            if col_block_index is not None:
                sel = np.ascontiguousarray(sel.reshape(n_rows, n_cols // 32, wt_block)[:, col_block_index, :])
            else:
                sel = np.ascontiguousarray(sel)
            return sel
        # Validate tensor exists even in dry-run
        t = get_t(src_name)
        assert int(t.shape[0]) == n_cols, f"{src_name} cols {t.shape[0]} != {n_cols}"
        emit_bytes(out_f, name, layer, wt, (n_rows, n_cols), prod)

    def emit_experts(out_f, name, layer, src_name, n_exp, rows_per_exp, n_cols):
        t = get_t(src_name)
        assert int(t.shape[0]) == n_cols and int(t.shape[1]) == rows_per_exp and int(t.shape[2]) == n_exp, \
            f"{src_name}: shape {list(map(int, t.shape))} != ({n_cols}, {rows_per_exp}, {n_exp})"
        nbytes = (n_exp * rows_per_exp * n_cols // 32) * et_block
        record(name, layer, et, (n_exp, rows_per_exp, n_cols), nbytes)
        if args.dry_run:
            return
        src_u8 = np.asarray(t.data).reshape(n_exp, -1)
        if t.tensor_type.name == "Q8_0" and et == Q40:
            # Process 32 experts at a time (~260 MB scratch) for fast OpenMP throughput + low RAM
            chunk_e = 32
            for e0 in range(0, n_exp, chunk_e):
                e1 = min(n_exp, e0 + chunk_e)
                q4 = convert_q80_bytes_to_q40(src_u8[e0:e1].reshape(-1))
                out_f.write(memoryview(q4))
        elif (t.tensor_type.name == "Q8_0" and et == Q80) or (t.tensor_type.name == "Q4_0" and et == Q40):
            flat = src_u8.reshape(-1)
            step = 64 << 20
            mv = memoryview(flat)
            for pos in range(0, len(mv), step):
                out_f.write(mv[pos:pos + step])
        else:
            raise RuntimeError(f"{src_name}: cannot convert {t.tensor_type.name} -> {args.expert_type}")

    if not args.dry_run:
        has_c = bool(get_q80_to_q40_c())
        print(f"Converting {args.gguf_path} -> {args.out_path} (dense={src_wt_name}, experts={args.expert_type}, openmp_c={has_c})")
        os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
        out_f = open(args.out_path, "wb")
        cur_off[0] = write_header(out_f, header)
    else:
        out_f = None
        cur_off[0] = (2 + 2 * len(header)) * 4

    t_start = time.time()
    try:
        emit_dense(out_f, "embedding", 0, "token_embd.weight", vocab, dim)
        for il in range(n_layers):
            b = f"blk.{il}"
            is_full = ((il + 1) % interval == 0)
            if is_full:
                emit_dense(out_f, "block_matmul_q", il, f"{b}.attn_q.weight", q_dim, dim, row_index=q_rows)
                emit_dense(out_f, "block_matmul_gate", il, f"{b}.attn_q.weight", q_dim, dim, row_index=gate_rows)
                emit_dense(out_f, "block_matmul_k", il, f"{b}.attn_k.weight", kv_dim, dim)
                emit_dense(out_f, "block_matmul_v", il, f"{b}.attn_v.weight", kv_dim, dim)
                emit_dense(out_f, "block_matmul_wo", il, f"{b}.attn_output.weight", dim, q_dim)
                emit_bytes(out_f, "block_norm_q", il, F32, (head_dim,), lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.attn_q_norm.weight")), dtype=np.float32))
                emit_bytes(out_f, "block_norm_k", il, F32, (head_dim,), lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.attn_k_norm.weight")), dtype=np.float32))
            else:
                emit_dense(out_f, "block_linear_matmul_q", il, f"{b}.attn_qkv.weight", lin_key, dim, row_start=0, row_end=lin_key)
                emit_dense(out_f, "block_linear_matmul_k", il, f"{b}.attn_qkv.weight", lin_key, dim, row_start=lin_key, row_end=2 * lin_key)
                emit_dense(out_f, "block_linear_matmul_v", il, f"{b}.attn_qkv.weight", lin_val, dim, row_index=2 * lin_key + val_rows)
                emit_dense(out_f, "block_linear_matmul_z", il, f"{b}.attn_gate.weight", lin_val, dim, row_index=val_rows)
                emit_dense(out_f, "block_linear_matmul_a", il, f"{b}.ssm_alpha.weight", n_val_heads, dim, row_index=val_heads)
                emit_dense(out_f, "block_linear_matmul_b", il, f"{b}.ssm_beta.weight", n_val_heads, dim, row_index=val_heads)
                emit_bytes(out_f, "block_linear_conv_q", il, F32, (lin_key, conv_k),
                           lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.ssm_conv1d.weight")).reshape(-1, conv_k)[0:lin_key], dtype=np.float32))
                emit_bytes(out_f, "block_linear_conv_k", il, F32, (lin_key, conv_k),
                           lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.ssm_conv1d.weight")).reshape(-1, conv_k)[lin_key:2*lin_key], dtype=np.float32))
                emit_bytes(out_f, "block_linear_conv_v", il, F32, (lin_val, conv_k),
                           lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.ssm_conv1d.weight")).reshape(-1, conv_k)[2*lin_key + val_rows], dtype=np.float32))
                def make_delta(b=b):
                    ssm_a = f32_data(get_t(f"{b}.ssm_a"))[val_heads]
                    if np.any(ssm_a >= 0):
                        raise RuntimeError(f"{b}.ssm_a has non-negative values (expected -exp(A_log))")
                    a_log = np.log(-ssm_a).astype(np.float32)
                    dt_b = f32_data(get_t(f"{b}.ssm_dt.bias"))[val_heads].astype(np.float32)
                    return np.ascontiguousarray(np.concatenate([a_log, dt_b]), dtype=np.float32)
                emit_bytes(out_f, "block_linear_delta", il, F32, (2, n_val_heads), make_delta)
                emit_bytes(out_f, "block_linear_norm", il, F32, (v_dim,),
                           lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.ssm_norm.weight")), dtype=np.float32))
                emit_dense(out_f, "block_matmul_wo", il, f"{b}.ssm_out.weight", dim, lin_val, col_block_index=val_blocks)

            emit_bytes(out_f, "block_moe_gate", il, F32, (n_experts, dim),
                       lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.ffn_gate_inp.weight")), dtype=np.float32))
            emit_experts(out_f, "block_matmul_w1", il, f"{b}.ffn_gate_exps.weight", n_experts, moe_hidden, dim)
            emit_experts(out_f, "block_matmul_w3", il, f"{b}.ffn_up_exps.weight", n_experts, moe_hidden, dim)
            emit_experts(out_f, "block_matmul_w2", il, f"{b}.ffn_down_exps.weight", n_experts, dim, moe_hidden)
            emit_dense(out_f, "block_shared_matmul_w1", il, f"{b}.ffn_gate_shexp.weight", sh_hidden, dim)
            emit_dense(out_f, "block_shared_matmul_w3", il, f"{b}.ffn_up_shexp.weight", sh_hidden, dim)
            emit_dense(out_f, "block_shared_matmul_w2", il, f"{b}.ffn_down_shexp.weight", dim, sh_hidden)
            emit_bytes(out_f, "block_shared_gate", il, F32, (dim,),
                       lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.ffn_gate_inp_shexp.weight")), dtype=np.float32))
            emit_bytes(out_f, "block_norm_0", il, F32, (dim,),
                       lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.attn_norm.weight")), dtype=np.float32))
            emit_bytes(out_f, "block_norm_1", il, F32, (dim,),
                       lambda b=b: np.ascontiguousarray(f32_data(get_t(f"{b}.post_attention_norm.weight")), dtype=np.float32))

            if not args.dry_run and ((il + 1) % 5 == 0 or il + 1 == n_layers):
                dt = time.time() - t_start
                gb = cur_off[0] / 1e9
                print(f"  layer {il+1:2d}/{n_layers}  written={gb:6.1f} GB  elapsed={dt:6.1f}s  ({gb/max(dt,1e-3):.2f} GB/s)", flush=True)

        emit_bytes(out_f, "final_norm", 0, F32, (dim,),
                   lambda: np.ascontiguousarray(f32_data(get_t("output_norm.weight")), dtype=np.float32))
        emit_dense(out_f, "final_matmul_logits", 0, "output.weight", vocab, dim)
    finally:
        if out_f is not None:
            out_f.close()

    if args.dry_run:
        print(f"DRY RUN OK: {len(manifest)} tensors, total={cur_off[0] / 1e9:.2f} GB ({cur_off[0]} bytes)")
    else:
        mpath = args.out_path + ".json"
        with open(mpath, "w") as mf:
            json.dump({"header": header, "total_bytes": cur_off[0], "tensors": manifest}, mf, indent=1)
        print(f"DONE: {args.out_path} ({cur_off[0] / 1e9:.2f} GB in {time.time() - t_start:.1f}s), manifest={mpath}")

if __name__ == "__main__":
    main()
