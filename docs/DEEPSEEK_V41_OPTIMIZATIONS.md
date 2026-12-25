# DeepSeek-V4.1-Flash Distributed CPU Optimization Guide

This document summarizes the architecture, optimizations, tuning knobs, and measured benchmarks for running **DeepSeek-V4.1-Flash** (40 layers, 256K context, MoE `MXFP4`, DSA compressed KV + indexer, split in-RAM Engram, and 3-layer DSpark speculative drafting) on a 4-node / 8-socket Broadwell-EP CPU cluster.

---

## 1. Reference Cluster & Physical Roofline

| Parameter | Value |
|---|---|
| Nodes / Sockets | 4 nodes (`hpc-a/b/c/d`), 8 × Intel Xeon E5-2696 v4 (20 threads/socket = 160 active inference threads) |
| Memory | 4-ch DDR4-2133 per socket (~68.3 GB/s peak, ~50 GB/s realizable) |
| Interconnect | 10GbE TCP (`10.10.0.1–4`) + intra-host POSIX SHM between NUMA sockets 0 & 1 |
| Model Footprint | ~298 GB main (`MXFP4` experts, `Q8_0` → on-the-fly `Q4_0` dense), 66 MB DSA sideband, 7.9 GB DSpark draft, 6-socket split in-RAM Engram |
| Single-Row (`rows=1`) Floor | ~1.57 GB/socket DRAM read (~31.4 ms) + 80 AllReduce barriers (~11 ms) ≈ **42.4 ms floor** vs **44.0 ms measured (~96% roofline)** |

---

## 2. Optimizations Implemented (`dsv41-flash`)

### A. Parallel Weight Loading & Memory Layout
* **Parallelized Streaming & Repacking (`aa019a5`, `fadfd91`, `c08a222`):** 4-thread `pread` + `MADV_SEQUENTIAL`, double-buffered 16-thread AVX2 repacking (`Q40x8`, `Q80x8`, `MXFP4x8`), parallel multi-socket weight sends, and once-per-host SHM broadcast relay (cuts cold 40L load to ~5.5–6 min).
* **Split In-RAM Engram (`db46001`, `048a7fc`, `6b046e1`):** Distributes Engram embedding tables across 6 sockets in RAM (`DLLAMA_ENGRAM_RAM=1,4,5,1,4,5`) backed by 2 MB THP (`MADV_HUGEPAGE`), synced via `SYNC_FROM_NODE` with batch token indices in `LlmControlPacket`.
* **2 MB Hugepages (`nn-cpu.cpp`):** 2 MB-aligned `mmap` + `madvise(MADV_HUGEPAGE)` slab arena backs >99% of model RAM (`~40.2 / 40.6 GB` `AnonHugePages` per socket), with opt-in local-NUMA-guarded `1 GB` HugeTLB slabs (`DLLAMA_HUGEPAGE_1GB=1`, `d172bc4`) that gracefully spill any remainder to 2 MB THP.

### B. Compute Kernels & On-the-Fly Quantization
* **Register-Tiled AVX2 `MultiPre` (`ddc97cb`, `2f3b8aa`):** Templated `MultiPre<M>` (`Q40x8`, `Q80x8`, `MXFP4x8`) for batched verification and L2-chunked `batch=32` prefill; `M=1` dispatches to 2×8 interleaved `Core` kernels (`426171d`).
* **On-the-Fly `Q8_0 → Q4_0` Dense Quantization (`eb36ed9`):** `DLLAMA_DENSE_Q4=q40_wqa` quantizes dense attention/FFN projections (`wq_a`, `wq_b`, `wo_a`, `wo_b`, shared FFN) to `Q4_0` during load with zero extra disk usage (~513 MB/socket less DRAM traffic per forward), keeping accuracy-critical weights (`final_logits`, `wkv`, `moe_gate`, `mHC`, `DSA`, `Engram`, `DSpark`) at `Q8_0`/`F32`.
* **Kernel & Op Fusions (`b11a2b3`, `8537100`, `ddad155`, `426171d`):**
  * 4-op MoE `W13` fusion + tail-folded shared gate.
  * Expert-outer / block-inner fused `[block_wo_b, cast, SYNC]` and `[block_moe_w2, block_sh_w2, moe_sum, sh_add, cast, SYNC]` eliminating ~80 MB/fwd intermediate DRAM traffic and 240 barriers/fwd.
  * Vectorized AVX2 clamped SwiGLU + direct-from-YMM `Q8_0` quantization (`dsv4SwigluClampQuant32_avx2`) and AVX2 softmax `exp`.
  * MQA multi-head KV tiling (`dsv4SwaDsaMultiHeadCore<H>`, `H=8/4/2/1`) so each KV vector loads once into L1 across 8 Q heads.
  * Zero-allocation AVX2 `dsv4HcPostForward_Q80_F32`, stack-allocated MoE/DSpark scratch buffers, and zero-alloc stable insertion sort (eliminating 1,600 contending `std::stable_sort` heap allocations/fwd).
  * Compiler LTO & safe fast-math flags (`-flto=auto -fno-math-errno -fno-trapping-math`).

### C. Distributed Network & Synchronization
* **2-Level Paired Host-Reduce (`27ed266`, `ddad155`, `426171d`):** Socket-1 workers reduce into local NUMA-0 leader over POSIX SHM first (4× less 10GbE NIC traffic), with parallel 3-thread 4-to-1 `q80AddNBlocks` host reduction.
* **Compact Logits Sync (`DLLAMA_TOPK_LOGITS=64`):** Workers transmit only top-64 logit pairs instead of the full vocabulary on every decode forward.
* **Socket Busy-Polling (`8a55f1b`):** Sets `SO_BUSY_POLL` (default 50 µs, configurable via `DLLAMA_BUSY_POLL_US`) alongside `TCP_NODELAY` and `TCP_QUICKACK` on cluster sockets.
* **Opt-In Split-Half Overlap (`DLLAMA_SPLIT_OVERLAP=1`):** Kept opt-in (off by default on Broadwell-EP + 10GbE since doubling 80 → 160 barriers hurts latency on small decode batches).

### D. Speculative Decoding (`src/spec-drafter.hpp`)
* **3-Layer DSpark Speculative Drafting (`940d537`, `2f3b8aa`):** 3-program executor (Program 0 = main model, Program 1 = DSpark draft block, Program 2 = DSpark Markov step + confidence head) with rollback-safe 2× SWA ring buffers.
* **Exact Lossless Rejection Sampling (`2f3b8aa`):** Implements Leviathan/Chen/DSpark exact rejection (`min(1, P/Q)` + residual `norm(max(0, P - Q))`) at `temperature > 0` using `topKLogits`.
* **Smooth Adaptive `E[tok/ms]` Draft Scheduler (`2f3b8aa`, `8a55f1b`):** Dynamically chooses draft length `k` per step maximizing expected tokens/ms using a smooth 2-parameter online linear latency model (`emaT0 + emaSlope * (r - 1)`) and online confidence calibration (`auto` in `/tmp/dspark_conf.txt`).
* **Extended O(1) Suffix Lookup (`3183c0a`, `b108bd3`):** Hash-indexed longest-suffix lookup over current conversation history (`m=2 → 3`, `m=3..4 → 5`, `m=5 → 8`, `m>=6 → /tmp/suffix_max.txt`, up to `k=15` with `BATCH_MODE_SPEC_OR_LAST > 16`), verified by DSpark step 0. Peak measured setting: **`suffix_max = 8`**.
* **Bit-Exact 2/3-Branch Mini-Tree Verification (`b108bd3`):** Evaluates flat candidate branches `[tok, t0, t1(, t2)]` at `[pos, pos+1, pos+1(, pos+1)]` in one verify forward with isolated per-branch SWA KV slots, DSA compressed KV & indexer K vectors (`ratio=1` & `ratio=2`), and Engram history, committing the winning branch on the next forward (`0.00e+00` diff in unit tests). Peak measured setting on CPU MoE: **`tree_mode = force2`** (2 branches on uncertain steps; 3rd branch regresses due to MoE expert fan-out cost).

### E. Multi-Slot LRU Prefix & KV Cache Reuse (`8a55f1b`, `554a96e`)
* **8-Slot LRU KV Cache Pool (`DLLAMA_KV_CACHE_SLOTS=8`, `554a96e`):** Keeps up to 8 simultaneous conversations in RAM across root and all 7 workers (saving SWA 2x rings, DSpark 2x rings, active DSA compressed KV/indexer K scaled to actual conversation length, Engram history, and per-slot `<think>` ring snapshots via zero-compute `LLM_PROGRAM_KV_SLOT` broadcast), so Open WebUI background title/tag jobs and switching between multiple open chats never evict active conversations.
* **Exact Token-Level LCP Matching (`src/dllama-api.cpp`):** Always renders and tokenizes the full conversation (`fullTokens`) and matches token-by-token against committed `kvTokens`, replacing fragile string-level `NaiveCache`.
* **Live 2× Ring Reuse:** When rollback distance `<= min(slidingWindow, dsparkSlidingWindow)` (128 tokens) with even DSA `ratio=2` alignment, skips directly to `startPos = lcp`.
* **2× Ring Snapshot for `<think>`-Stripped Turns (`gDsv4KvSnapOp`):** Automatically snapshots the ~11.3 MB/socket SWA + DSpark 2× rings at the end of prefill. When a thinking turn emits >128 tokens and clients (Open WebUI / Chat UI) strip `<think>...</think>` on the next turn, restores the snapshot in `<0.3 ms` while preserving linear DSA compressed KV, DSA indexer K, and Engram history (`0.00e+00` diff in unit tests).

### F. OS, Network & Hardware Tuning (All 4 Nodes)
* **TCP Sysctls (`/etc/sysctl.d/99-hpc-llm-tcp.conf`):**
  ```ini
  net.ipv4.tcp_slow_start_after_idle = 0
  net.ipv4.tcp_low_latency = 1
  net.core.busy_poll = 50
  net.core.busy_read = 50
  ```
* **CPU Governor & C-States (`/etc/systemd/system/hpc-perf-tune.service`):** Sets `scaling_governor = performance` and disables deep C-states (`C3` & `C6`, leaving `POLL`/`C1`/`C1E`) across all 4 nodes.
* **RAPL Power Limits:** Restored factory `150 W` steady / `180 W` short-term limits on `hpc-b` and `hpc-d` (removed 125 W cap that created AllReduce straggler latency).

### G. Observability & Chat Template
* **Official DeepSeek-V4.1 Chat Template & API (`f97b1bc`, `265155a`):** Supports BOS, `reasoning_effort` (`none` / `low` / `medium` / `high`), `top_p`, and per-request RNG seeding.
* **Built-In Telemetry (`058c74d`, `5fc8c15`, `10b22fb`):** Exposes `/api/metrics` (JSON, including `rows=1..16` histograms), `/metrics` (Prometheus for Grafana), `/health`, and live web dashboard.

---

## 3. Benchmark Summary (40L 128K Live Cluster)

### Per-Row Forward Latency Progression
| Batch Rows (`k+1`) | Early Baseline | After Opts 1–5 + Sysctl (`426171d`) | Final (Uncapped `b/d` + Perf Gov + No C3/C6 + `SO_BUSY_POLL`, `8a55f1b`) |
|---|---:|---:|---:|
| `rows=1` (`k=0`) | 60.1 ms | 43.7–46.4 ms | **44.0 ms** (-26.8%) |
| `rows=2` (`k=1`) | 76.2 ms | 57.3–57.7 ms | **57.1 ms** (-25.1%) |
| `rows=3` (`k=2`) | 91.8 ms | 70.8–71.8 ms | **70.7 ms** (-23.0%) |
| `rows=4` (`k=3`) | 106.4 ms | 82.3–84.1 ms | **82.3 ms** (-22.7%) |
| `rows=5` (`k=4`) | 118.9 ms | 91.0–93.5 ms | **90.7 ms** (-23.7%) |
| `rows=6` (`k=5`) | 131.5 ms | 105.9–113.7 ms | **106.1 ms** (-19.3%) |
| `rows=9` (`k=8`) | — | 153.6 ms | **143.4 ms** |

### Decode & Prefill Throughput
| Workload | Throughput | Notes |
|---|---:|---|
| 1,700-token Prefill (`batch=32`) | **73.0 tok/s** | Up from 59.2 tok/s (+23.3%, 256K context + 223x1GB HugeTLB); exact recall |
| Prose (`EXPLAIN`, `temp=1.0`) | **28–31 tok/s** | `tree_mode=force2` yields **+4.0%** on uncertain prose (`26.55 → 27.62 tok/s`, `tok/fwd 1.91 → 2.12`) |
| Thinking (`THINK`, `effort=low`) | **35–37 tok/s** | Exact math recall (`10:36 AM`) |
| Code Generation (`CODE`) | **37–41 tok/s** | ~3.4–4.1 `tok/fwd` |
| Code / JSON Edits (`RENAME`, `REFACTOR`, `JSON_EDIT`) | **42–46.3 tok/s** | Peak `46.27 tok/s` on `RENAME` with `suffix_max=8` |

### Multi-Turn KV Prefix Reuse (1,700-Token Dual-Passcode Document)
| Mode | Turn 1 (Cold) TTFT | Turn 2 (Cached) TTFT | Tokens Reused | Speedup | Recall |
|---|---:|---:|---|---:|---|
| Non-thinking (`live` 2× ring) | 23.68 s | **0.60 s** | `1,702 / 1,726` | **39.5×** | Exact PASS |
| Thinking (`<think>` stripped >256 tok, `snapshot`) | 25.04 s | **4.44 s** | `1,734 / 2,016` | **5.6×** | Exact PASS |

---

## 4. Environment Variables & Runtime Knobs

| Variable / File | Recommended Production Value | Purpose |
|---|---|---|
| `DLLAMA_DENSE_Q4` | `q40_wqa` | On-the-fly `Q8_0 → Q4_0` dense projection quantization during load |
| `DLLAMA_ENGRAM_RAM` | `1,4,5,1,4,5` | Pin split Engram tables in RAM across worker sockets |
| `DLLAMA_ROUTER_Q80` | `1` | Repacked `Q80x8` router kernel |
| `DLLAMA_TOPK_LOGITS` | `64` | Sync only top-64 logits per worker slice |
| `DLLAMA_DSA_MODEL` | `.../dllama_dsa_dsv41_q80.m` | 66 MB DSA compressed KV + indexer sideband |
| `DLLAMA_DSPARK_MODEL` | `.../dllama_dspark_dsv41_mxfp4_q80.m` | 3-layer DSpark speculative draft model |
| `DLLAMA_BUSY_POLL_US` | `50` (default) | Per-socket `SO_BUSY_POLL` microseconds |
| `/tmp/dspark_conf.txt` (`DLLAMA_DSPARK_CONF_FILE`) | `auto` | Live confidence mode (`auto` or fixed threshold e.g. `0.50`) |
| `/tmp/suffix_max.txt` (`DLLAMA_SUFFIX_MAX_FILE`) | `8` | Live extended O(1) suffix max draft length (`0..15`) |
| `/tmp/tree_mode.txt` | `force2` | Live mini-tree verification mode (`0`, `auto`, `force2`, `force3`) |
| `DLLAMA_KV_CACHE_SLOTS` | `8` | Multi-slot LRU KV prefix cache slots (default 8, 1..32) |
| `DLLAMA_HUGEPAGE_1GB` | `1` | Use local-NUMA 1 GB HugeTLB slabs when available, spilling to 2 MB THP |

---

## 5. Build, Test & Launch

```bash
# Clean LTO build (always run make clean after editing headers)
make clean && make -j16 dllama dllama-api dsv41-ops-test

# Bit-exact unit tests (SWA, DSA ratio=1/2, Engram, DSpark, 3-branch mini-tree, multi-turn ring snapshot)
./dsv41-ops-test
DLLAMA_DENSE_Q4=q40_wqa ./dsv41-ops-test

# Launch 40L 256K cluster on an active Slurm allocation (named llm-dl)
bash scripts/launch-dsv41-cluster.sh
```
