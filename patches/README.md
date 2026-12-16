# Upstream PR Provenance & Local Patch Index

Every bug discovered during our 2× DGX Spark / GB10 (SM121) bring-up (`m5` → `m12`) was fixed cleanly and contributed upstream:

## Upstream PRs

| Repository & PR | Title | Status |
| --- | --- | --- |
| [`local-inference-lab/flashinfer#397`](https://github.com/local-inference-lab/flashinfer/pull/397) | Narrow speculative `w4a16` packed-route CSF programs via `Plan._active_compile_jobs` (fixes `speculative4x8` residency failure on SM121) | **Merged** |
| [`local-inference-lab/flashinfer#356`](https://github.com/local-inference-lab/flashinfer/pull/356) | Fingerprint external `@cute.jit` modules by file bytes so JIT code rewrite preserves `ProgramKey` | **Merged** |
| [`local-inference-lab/flashinfer#355`](https://github.com/local-inference-lab/flashinfer/pull/355) | Route `w4a16` `_make_workspace` via `allocate_constant` & attach `TrellisMxSmallM` compiled programs | **Merged** |
| [`local-inference-lab/hyperflare-recipes#336`](https://github.com/local-inference-lab/hyperflare-recipes/pull/336) | Supply representative `benchmark_call` in `PreparedFusedSwiGLUDown` (unblocks `--prefill-chunk-size 8192` SM121 tuning) | **Merged** |
| [`NVIDIA/hyperflare-inference#810`](https://github.com/NVIDIA/hyperflare-inference/pull/810) | Fail fast on repeated TML invoke markers and add lazy `TmlFrameGuard` | **Merged** |
| [`NVIDIA/hyperflare-inference#717`](https://github.com/NVIDIA/hyperflare-inference/pull/717) | Accept `F16` and `I16` dtypes in safetensors checkpoint inspection | **Merged** |
| [`NVIDIA/hyperflare-inference#1008`](https://github.com/NVIDIA/hyperflare-inference/pull/1008) & [`recipes#345`](https://github.com/local-inference-lab/hyperflare-recipes/pull/345) | Async in-graph speculative grammar delivery (TP2 `PreparedBroadcast` + `llguidance` `rollback()` receipts) | **Merged** |
| [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391) | Accept observed `feels_like` and `dew_point` weather fields in `TC-25`, `TC-37`, `TC-41`, and `TC-42` | **Merged** |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | Normalize client think-off fields (`thinking: false`, `enable_thinking: false`, `effort="none"`) across Jinja/TMLv0/DeepSeek templates (8/8 compliance) | **Ready To Merge** *(needs rebase)* |
| [`NVIDIA/hyperflare-inference#954`](https://github.com/NVIDIA/hyperflare-inference/pull/954) | Declare `b12x` dependencies and load materialized programs in `_PreparedRoce` | **Ready To Merge** *(needs rebase)* |
| [`NVIDIA/hyperflare-inference#1049`](https://github.com/NVIDIA/hyperflare-inference/pull/1049) | Stratify `Decode`/`Speculative` cost estimates by active KV context length (`DecodeCostModel`) | **Changes Requested (R2)** *(needs rebase)* |
| [`NVIDIA/hyperflare-inference#766`](https://github.com/NVIDIA/hyperflare-inference/pull/766) | Design A mixed-grammar pipelining with O(1) TTL-bounded drain memoization & `Lifecycle.tla` proof | **Closed** *(superseded by `#1008`)* |

## Local Patches in This Directory (`m10.1-vtd` Rollback / Offline Reference)

- **`hyperflare-inference-m101-vtd-and-hooks.patch`**: Ports per-position 3D speculative grammar masks (`#794`, `SPECULATIVE_GRAMMAR_MASK = 48`, `SPECULATIVE_GRAMMAR_COUNT = 49`), survival prefix truncation, VTD-aware adaptive width capping, `ReadbackCopyBatch` `draft_tokens` coalescing, plus `FLARE_ALLOW_GREEDY=1` and `FLARE_CHAT_TEMPLATE_OVERRIDE` hooks onto `v0.7.4`.
- **`hyperflare-recipes-m101-vtd-dflash2.patch`**: Implements `PreparedVtdDFlash2Round` (Verify-Then-Draft DFlash2 `w=8` with 21 KB sparse support cache, 3D speculative grammar mask wiring, and unmasked Phase-B drafting hooks in `draft_sampling.py` for both `PreparedDraftDistribution` and `fused_selector_draft_walk`).
- **`hyperflare-recipes-pr336-swiglu-down-bench.patch`**: Standalone patch of `local-inference-lab/hyperflare-recipes#336` (now merged upstream) for offline builds.
