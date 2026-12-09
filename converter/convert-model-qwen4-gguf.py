"""Qwen4 (llama.cpp "qwen4exp" GGUF, Q4_0) -> distributed-llama .m

Usage: python convert-model-qwen4-gguf.py <model.gguf> <name> [--dry-run]

Q4_0 blocks are copied byte for byte (same layout as distributed-llama Q40), so the weights are identical to the
ones llama.cpp runs. The GGUF must have every matmul weight as Q4_0, output head included
(llama-quantize --output-tensor-type q4_0 ... Q4_0). A manifest <output>.json lists every tensor with its offset.

File: header (magic, size, int32 key/value pairs), then tensors in the order built by plan() below.
Main part: embedding, PLE, layers 0..n-1, head mixer, logits. Trailing parts: indexer, MTP block.

Linear attention value heads are reordered. The GGUF pairs value head i with key head i % nKeyHeads; the file
pairs value head i with key head i // (nValueHeads / nKeyHeads), as distributed-llama's gated delta net does,
so that a node which owns a run of key heads also owns their value heads.
"""
import json, os, struct, sys
import numpy as np

sys.path.insert(0, os.environ.get('GGUF_PY', os.path.expanduser('~/llm/src/llama.cpp/gguf-py')))
from gguf import GGUFReader

HEADER_MAGIC = 0xA00ABCF
ARCH_QWEN4_MOE = 0xABCF01
F32, F16, Q40, Q80, I64 = 0, 1, 2, 3, 100
TYPE_NAMES = {F32: 'f32', Q40: 'q40', I64: 'i64'}
HEADER_KEYS = {k: i for i, k in enumerate([
    'version', 'arch_type', 'dim', 'n_layers', 'n_heads', 'n_kv_heads', 'vocab_size', 'max_seq_len', 'rope_theta',
    'weights_float_type', 'head_dim', 'rotary_dim', 'norm_epsilon', 'full_attention_interval',
    'linear_conv_kernel_dim', 'linear_key_head_dim', 'linear_value_head_dim', 'linear_n_key_heads', 'linear_n_value_heads',
    'n_experts', 'n_active_experts', 'moe_hidden_dim', 'shared_hidden_dim', 'hc_count', 'hc_low_rank',
    'ple_layer', 'ple_ngram_size', 'ple_heads_per_ngram', 'ple_conv_kernel', 'ple_head_dim', 'ple_n_rows',
    'ple_eos_token_id', 'ple_image_token_id', 'rope_section_0', 'rope_section_1', 'rope_section_2',
    'indexer_n_heads', 'indexer_head_dim', 'indexer_top_k', 'indexer_compress_ratio', 'n_mtp_layers',
])}
Q4_BLOCK = 18  # f16 scale + 16 bytes of nibbles for 32 values


class Source:
    def __init__(self, path):
        self.reader = GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}

    def kv(self, key, default=None):
        f = self.reader.fields.get(key)
        return default if f is None else f.contents()

    def tensor(self, name):
        if name not in self.tensors:
            raise Exception(f'Missing tensor: {name}')
        return self.tensors[name]


def q4Rows(t, nCols):
    """Q4_0 tensor as (rows, bytesPerRow) uint8, checked against the expected column count."""
    if t.tensor_type.name != 'Q4_0':
        raise Exception(f'{t.name}: expected Q4_0, got {t.tensor_type.name} (use a GGUF made with --output-tensor-type q4_0)')
    if int(t.shape[0]) != nCols or nCols % 32 != 0:
        raise Exception(f'{t.name}: expected {nCols} columns, got {list(map(int, t.shape))}')
    return np.asarray(t.data).reshape(-1, nCols // 32 * Q4_BLOCK)


def f32Data(t):
    name = t.tensor_type.name
    d = np.asarray(t.data)
    if name == 'F32':
        return d.astype(np.float32, copy=False).reshape(-1)
    if name == 'F16':
        return d.astype(np.float32).reshape(-1)
    if name == 'BF16':
        return (d.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if name == 'Q4_0':
        b = d.reshape(-1, Q4_BLOCK)
        scale = b[:, :2].copy().view(np.float16).astype(np.float32)  # (blocks, 1)
        qs = b[:, 2:]
        vals = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.float32) - 8.0
        return (vals * scale).reshape(-1)
    raise Exception(f'{t.name}: unsupported type {name}')


class Plan:
    def __init__(self, src):
        self.src = src
        self.items = []
        self.header = {}

    # entry: (name, layer, type, shape, producer) ; producer() yields byte chunks
    def addQ40(self, name, layer, source, nRows, nCols, rowStart=None, rowEnd=None, rowIndex=None, colBlockIndex=None):
        t = self.src.tensor(source)
        rows = q4Rows(t, nCols)
        total = rows.shape[0]
        if rowIndex is not None:
            sel = lambda: rows[rowIndex]
            n = len(rowIndex)
        else:
            a, b = (0, total) if rowStart is None else (rowStart, rowEnd)
            sel = lambda: rows[a:b]
            n = b - a
            if b > total:
                raise Exception(f'{source}: rows {a}:{b} out of {total}')
        if n != nRows:
            raise Exception(f'{name}: expected {nRows} rows, selected {n} from {source} ({total} rows)')
        if colBlockIndex is not None:  # reorder columns in units of whole Q4 blocks (32 columns)
            assert len(colBlockIndex) == nCols // 32
            pick = sel
            sel = lambda: np.ascontiguousarray(pick().reshape(n, nCols // 32, Q4_BLOCK)[:, colBlockIndex, :])
        self.items.append((name, layer, Q40, (nRows, nCols), source, lambda: chunks(sel())))

    def addF32(self, name, layer, source, shape, transform=None):
        t = self.src.tensor(source)
        def produce():
            d = f32Data(t)
            if transform is not None:
                d = transform(d)
            if d.size != int(np.prod(shape)):
                raise Exception(f'{name}: expected {shape}, got {d.size} values from {source}')
            return chunks(np.ascontiguousarray(d, dtype=np.float32))
        if transform is None and int(np.prod([int(x) for x in t.shape])) != int(np.prod(shape)):
            raise Exception(f'{name}: expected {shape}, source {source} has {list(map(int, t.shape))}')
        self.items.append((name, layer, F32, tuple(shape), source, produce))

    def addI64(self, name, layer, values, source):
        arr = np.asarray(values, dtype=np.int64)
        self.items.append((name, layer, I64, (len(arr),), source, lambda: [arr.tobytes()]))


def chunks(arr, step=64 << 20):
    flat = arr.reshape(-1).view(np.uint8) if arr.dtype != np.uint8 else arr.reshape(-1)
    for i in range(0, flat.size, step):
        yield flat[i:i + step].tobytes()


def plan(src):
    A = 'qwen4exp.'
    kv = src.kv
    p = Plan(src)
    dim = kv(A + 'embedding_length')
    nBlocks = kv(A + 'block_count')
    nMtp = kv(A + 'nextn_predict_layers', 0)
    nLayers = nBlocks - nMtp
    nHeads = kv(A + 'attention.head_count')
    nKvHeads = kv(A + 'attention.head_count_kv')
    headDim = kv(A + 'attention.key_length')
    vocab = int(src.tensor('token_embd.weight').shape[1])
    interval = kv(A + 'full_attention_interval')
    kDim = kv(A + 'ssm.state_size')          # 128
    nKeyHeads = kv(A + 'ssm.group_count')    # 16
    nValHeads = kv(A + 'ssm.time_step_rank')  # 32
    convK = kv(A + 'ssm.conv_kernel')
    linKey = kDim * nKeyHeads
    linVal = kDim * nValHeads
    if linVal != kv(A + 'ssm.inner_size'):
        raise Exception('Unexpected ssm.inner_size')
    nExperts, nActive = kv(A + 'expert_count'), kv(A + 'expert_used_count')
    ffExp, ffSh = kv(A + 'expert_feed_forward_length'), kv(A + 'expert_shared_feed_forward_length')
    hc, hcLow = kv(A + 'hyper_connection.count'), kv(A + 'hyper_connection.low_rank')
    hcDim = hc * dim
    qDim, kvDim = nHeads * headDim, nKvHeads * headDim
    eps = kv(A + 'attention.layer_norm_rms_epsilon')
    if abs(eps - 1e-6) > 1e-9:
        raise Exception(f'Unsupported epsilon {eps}')
    sections = list(kv(A + 'rope.dimension_sections'))
    pleLayers = list(kv(A + 'ple.layers', []))
    if len(pleLayers) != 1:
        raise Exception('Exactly one PLE layer is supported')
    pleNgram, pleHpn = kv(A + 'ple.ngram_size'), kv(A + 'ple.heads_per_ngram')
    pleHeadDim = kv(A + 'embedding_length_per_layer_input')
    pleRows = int(src.tensor('per_layer_token_embd.weight').shape[1])
    pleHeads = (pleNgram - 1) * pleHpn
    ratios = [r for r in kv(A + 'attention.compress_ratios') if r]
    isLinear = [(i + 1) % interval != 0 for i in range(nLayers)]

    p.header = {
        'version': 0, 'arch_type': ARCH_QWEN4_MOE, 'dim': dim, 'n_layers': nLayers, 'n_heads': nHeads,
        'n_kv_heads': nKvHeads, 'vocab_size': vocab, 'max_seq_len': kv(A + 'context_length'),
        'rope_theta': int(kv(A + 'rope.freq_base')), 'weights_float_type': Q40, 'head_dim': headDim,
        'rotary_dim': kv(A + 'rope.dimension_count'), 'norm_epsilon': 6, 'full_attention_interval': interval,
        'linear_conv_kernel_dim': convK, 'linear_key_head_dim': kDim, 'linear_value_head_dim': kDim,
        'linear_n_key_heads': nKeyHeads, 'linear_n_value_heads': nValHeads,
        'n_experts': nExperts, 'n_active_experts': nActive, 'moe_hidden_dim': ffExp, 'shared_hidden_dim': ffSh,
        'hc_count': hc, 'hc_low_rank': hcLow,
        'ple_layer': pleLayers[0], 'ple_ngram_size': pleNgram, 'ple_heads_per_ngram': pleHpn,
        'ple_conv_kernel': kv(A + 'ple.conv_kernel'), 'ple_head_dim': pleHeadDim, 'ple_n_rows': pleRows,
        'ple_eos_token_id': kv(A + 'ple.eos_token_id'), 'ple_image_token_id': kv(A + 'ple.image_token_id', 0),
        'rope_section_0': sections[0], 'rope_section_1': sections[1], 'rope_section_2': sections[2],
        'indexer_n_heads': kv(A + 'attention.indexer.head_count'), 'indexer_head_dim': kv(A + 'attention.indexer.key_length'),
        'indexer_top_k': kv(A + 'attention.indexer.top_k'), 'indexer_compress_ratio': ratios[0] if ratios else 0,
        'n_mtp_layers': nMtp,
    }

    def hcMixer(prefix, layer, src_prefix):
        p.addF32(f'{prefix}_norm', layer, f'{src_prefix}_norm.weight', (hcDim,))
        p.addQ40(f'{prefix}_down', layer, f'{src_prefix}_down_inject.weight', hcLow, hcDim, 0, hcLow)
        p.addQ40(f'{prefix}_inject', layer, f'{src_prefix}_down_inject.weight', hc, hcDim, hcLow, hcLow + hc)
        p.addQ40(f'{prefix}_up', layer, f'{src_prefix}_up.weight', hcDim, hcLow)

    def fullAttention(layer, b):
        # per head: headDim query rows, then headDim gate rows
        idx = np.arange(qDim * 2).reshape(nHeads, 2, headDim)
        p.addQ40('block_matmul_q', layer, f'{b}.attn_q.weight', qDim, dim, rowIndex=idx[:, 0, :].reshape(-1))
        p.addQ40('block_matmul_gate', layer, f'{b}.attn_q.weight', qDim, dim, rowIndex=idx[:, 1, :].reshape(-1))
        p.addQ40('block_matmul_k', layer, f'{b}.attn_k.weight', kvDim, dim)
        p.addQ40('block_matmul_v', layer, f'{b}.attn_v.weight', kvDim, dim)
        p.addQ40('block_matmul_wo', layer, f'{b}.attn_output.weight', dim, qDim)
        p.addF32('block_norm_q', layer, f'{b}.attn_q_norm.weight', (headDim,))
        p.addF32('block_norm_k', layer, f'{b}.attn_k_norm.weight', (headDim,))

    # value head order: file head j is GGUF head (j % rep) * nKeyHeads + j // rep (see the note at the top)
    rep = nValHeads // nKeyHeads
    valHeads = np.array([(j % rep) * nKeyHeads + j // rep for j in range(nValHeads)])
    valRows = (valHeads[:, None] * kDim + np.arange(kDim)[None, :]).reshape(-1)
    valBlocks = (valHeads[:, None] * (kDim // 32) + np.arange(kDim // 32)[None, :]).reshape(-1)

    def linearAttention(layer, b):
        qkvz = f'{b}.attn_qkv_gate.weight'
        o = [0, linKey, 2 * linKey, 2 * linKey + linVal, 2 * linKey + 2 * linVal]
        for i, n in enumerate(['q', 'k']):
            p.addQ40(f'block_linear_matmul_{n}', layer, qkvz, o[i + 1] - o[i], dim, o[i], o[i + 1])
        p.addQ40('block_linear_matmul_v', layer, qkvz, linVal, dim, rowIndex=o[2] + valRows)
        p.addQ40('block_linear_matmul_z', layer, qkvz, linVal, dim, rowIndex=o[3] + valRows)
        ba = f'{b}.ssm_beta_alpha.weight'
        p.addQ40('block_linear_matmul_b', layer, ba, nValHeads, dim, rowIndex=valHeads)
        p.addQ40('block_linear_matmul_a', layer, ba, nValHeads, dim, rowIndex=nValHeads + valHeads)
        conv = f'{b}.ssm_conv1d.weight'  # [kernel, channels]: one kernel per channel
        for i, n in enumerate(['q', 'k']):
            a, e = o[i], o[i + 1]
            p.addF32(f'block_linear_conv_{n}', layer, conv, (e - a, convK),
                (lambda a, e: lambda d: d.reshape(-1, convK)[a:e].reshape(-1))(a, e))
        p.addF32('block_linear_conv_v', layer, conv, (linVal, convK),
            lambda d: d.reshape(-1, convK)[o[2] + valRows].reshape(-1))
        p.addF32('block_linear_delta.a', layer, f'{b}.ssm_a', (nValHeads,), lambda d: d[valHeads])  # -exp(A_log), as llama.cpp stores it
        p.addF32('block_linear_delta.dt_bias', layer, f'{b}.ssm_dt.bias', (nValHeads,), lambda d: d[valHeads])
        p.addF32('block_linear_norm', layer, f'{b}.ssm_norm.weight', (kDim,))
        p.addQ40('block_matmul_wo', layer, f'{b}.ssm_out.weight', dim, linVal, colBlockIndex=valBlocks)

    def moe(layer, b):
        p.addF32('block_moe_gate', layer, f'{b}.ffn_gate_inp.weight', (nExperts, dim))
        p.addQ40('block_matmul_w1', layer, f'{b}.ffn_gate_exps.weight', nExperts * ffExp, dim)
        p.addQ40('block_matmul_w3', layer, f'{b}.ffn_up_exps.weight', nExperts * ffExp, dim)
        p.addQ40('block_matmul_w2', layer, f'{b}.ffn_down_exps.weight', nExperts * dim, ffExp)
        p.addQ40('block_shared_matmul_w1', layer, f'{b}.ffn_gate_shexp.weight', ffSh, dim)
        p.addQ40('block_shared_matmul_w3', layer, f'{b}.ffn_up_shexp.weight', ffSh, dim)
        p.addQ40('block_shared_matmul_w2', layer, f'{b}.ffn_down_shexp.weight', dim, ffSh)
        p.addF32('block_shared_gate', layer, f'{b}.ffn_gate_inp_shexp.weight', (dim,))

    def indexer(layer, b):
        ih, idim = p.header['indexer_n_heads'], p.header['indexer_head_dim']
        p.addF32('block_indexer_q_proj', layer, f'{b}.indexer.q_proj.weight', (ih * idim, dim))
        p.addF32('block_indexer_k_proj', layer, f'{b}.indexer.k_proj.weight', (idim, dim))
        p.addF32('block_indexer_q_norm', layer, f'{b}.indexer.q_norm.weight', (idim,))
        p.addF32('block_indexer_k_norm', layer, f'{b}.indexer.k_norm.weight', (idim,))

    # --- main part ---
    p.addF32('embedding', 0, 'token_embd.weight', (vocab, dim))
    pl = pleLayers[0]
    p.addQ40('ple_table', pl, 'per_layer_token_embd.weight', pleRows, pleHeadDim)
    hashValues = (list(kv(A + 'ple.layer_multipliers'))[:pleNgram] + list(kv(A + 'ple.head_offsets'))[:pleHeads]
        + list(kv(A + 'ple.head_vocab_sizes'))[:pleHeads])
    p.addI64('ple_hash', pl, hashValues, 'kv: multipliers, head offsets, head vocab sizes')
    p.addQ40('ple_key', pl, f'blk.{pl}.ple_key.weight', hcDim, pleHeads * pleHeadDim)
    p.addQ40('ple_value', pl, f'blk.{pl}.ple_value.weight', dim, pleHeads * pleHeadDim)
    p.addF32('ple_norm_key', pl, f'blk.{pl}.ple_norm_key.weight', (hcDim,))
    p.addF32('ple_norm_query', pl, f'blk.{pl}.ple_norm_query.weight', (hcDim,))
    p.addF32('ple_norm_conv', pl, f'blk.{pl}.ple_norm_conv.weight', (hcDim,))
    p.addF32('ple_conv', pl, f'blk.{pl}.ple_conv1d.weight', (hcDim, p.header['ple_conv_kernel']))

    def block(layer, linear):
        b = f'blk.{layer}'
        hcMixer('block_hc_att', layer, f'{b}.hc_attn')
        (linearAttention if linear else fullAttention)(layer, b)
        hcMixer('block_hc_ff', layer, f'{b}.hc_ffn')
        moe(layer, b)

    for layer in range(nLayers):
        block(layer, isLinear[layer])
    p.addF32('final_hc_norm', 0, 'output_hc_norm.weight', (hcDim,))
    p.addQ40('final_hc_down', 0, 'output_hc_down.weight', hcLow, hcDim)
    p.addQ40('final_hc_up', 0, 'output_hc_up.weight', hcDim, hcLow)
    p.addQ40('final_matmul_logits', 0, 'output.weight', vocab, dim)
    mainEnd = len(p.items)

    # --- trailing part 1: sparse attention indexer of the full-attention layers ---
    for layer in range(nLayers):
        if not isLinear[layer]:
            indexer(layer, f'blk.{layer}')
    indexerEnd = len(p.items)

    # --- trailing part 2: MTP (next-token draft) blocks ---
    for layer in range(nLayers, nBlocks):
        b = f'blk.{layer}'
        block(layer, False)
        indexer(layer, b)
        p.addQ40('mtp_eh_proj', layer, f'{b}.nextn.eh_proj.weight', dim, 2 * dim)
        p.addF32('mtp_enorm', layer, f'{b}.nextn.enorm.weight', (dim,))
        p.addF32('mtp_hnorm', layer, f'{b}.nextn.hnorm.weight', (hcDim,))
        p.addF32('mtp_hc_norm', layer, f'{b}.nextn.hc_head_norm.weight', (hcDim,))
        p.addQ40('mtp_hc_down', layer, f'{b}.nextn.hc_head_down.weight', hcLow, hcDim)
        p.addQ40('mtp_hc_up', layer, f'{b}.nextn.hc_head_up.weight', hcDim, hcLow)
    p.parts = {'main': mainEnd, 'indexer': indexerEnd, 'mtp': len(p.items)}

    used = {it[4] for it in p.items}
    unused = sorted(n for n in src.tensors if n not in used)
    if unused:
        raise Exception(f'Tensors not converted: {unused[:10]}')
    return p


def nBytesOf(typ, shape):
    n = int(np.prod(shape))
    return {F32: n * 4, I64: n * 8, Q40: n // 32 * Q4_BLOCK}[typ]


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    path, name = sys.argv[1], sys.argv[2]
    dryRun = '--dry-run' in sys.argv[3:]
    src = Source(path)
    p = plan(src)
    for k, v in p.header.items():
        print(f'🎓 {k}: {v}')
    headerData = b''.join(struct.pack('ii', HEADER_KEYS[k], int(v)) for k, v in p.header.items())
    headerSize = 8 + len(headerData)
    offset = headerSize
    manifest = {'source': os.path.basename(path), 'header': p.header, 'header_size': headerSize, 'parts': {}, 'tensors': []}
    for i, (tname, layer, typ, shape, source, _) in enumerate(p.items):
        nb = nBytesOf(typ, shape)
        manifest['tensors'].append({'index': i, 'name': tname, 'layer': layer, 'type': TYPE_NAMES[typ],
            'shape': list(map(int, shape)), 'offset': offset, 'bytes': nb, 'source': source})
        offset += nb
    for part, end in p.parts.items():
        manifest['parts'][part] = {'end_index': end,
            'end_offset': manifest['tensors'][end - 1]['offset'] + manifest['tensors'][end - 1]['bytes']}
    print(f'✅ {len(p.items)} tensors, {offset / 1e9:.2f} GB; main part ends at {manifest["parts"]["main"]["end_offset"] / 1e9:.2f} GB')
    out = f'dllama_model_{name}_q40.m'
    if dryRun:
        return
    with open(out, 'wb') as f:
        f.write(struct.pack('ii', HEADER_MAGIC, headerSize))
        f.write(headerData)
        for (tname, layer, typ, shape, source, produce), m in zip(p.items, manifest['tensors']):
            assert f.tell() == m['offset'], (tname, f.tell(), m['offset'])
            n = 0
            for chunk in produce():
                f.write(chunk); n += len(chunk)
            if n != m['bytes']:
                raise Exception(f'{tname} layer {layer}: wrote {n} bytes, expected {m["bytes"]}')
    with open(out + '.json', 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'✅ {out} created')


if __name__ == '__main__':
    main()
