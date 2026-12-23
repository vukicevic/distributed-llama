# Model Modules

Each model architecture lives in its own self-contained folder under `src/models/<name>/`:

- `src/models/llama/` — Llama / Qwen2 / Qwen3 / SmolLM2 (uses core `src/nn/` ops)
- `src/models/qwen35/` — Qwen3.5 hybrid linear/full attention MoE
- `src/models/qwen4/` — Qwen4 (mHC, PLE, QSA sparse indexer, MTP draft, custom Qwen4 ops & fusions)
- `src/models/dsv41/` — DeepSeek-V4.1-Flash (single-pass mHC, Engram, SWA-128, MXFP4 MoE, custom DSV4.1 ops)

## Adding a new model

1. Add a magic value (`LLM_MAGIC_<NAME>`) in `src/graphs/graph.hpp` and any new `OP_*` enum values + config structs in `src/nn/nn-core.hpp` / `src/nn/nn-core.cpp`.
2. Create `src/models/<name>/<name>-graph.{hpp,cpp}` subclassing `LlmModel` (override `hasRecurrentState()`, `maxSpecDraft()`, `hasDraftBlock()` if needed) and self-register with:
   ```cpp
   static LlmModelRegistrar sMyModelRegistrar(&getMyLlmModel());
   ```
3. If the model needs bespoke CPU kernels, put them in `src/models/<name>/<name>-ops.cpp` (including `../../nn/nn-cpu-ops-internal.hpp`) and self-register via `registerCpuOp(...)`.
4. Run `make dllama dllama-api` — `Makefile` automatically discovers and links all `src/models/*/*.cpp`.
