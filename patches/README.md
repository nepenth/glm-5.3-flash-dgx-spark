# `m10.1-vtd` Patch & Upstream PR Index

Every bug discovered during our 2× DGX Spark / GB10 (SM121) bring-up was fixed cleanly and contributed upstream:

## Upstream PRs (All 4 Rated `Ready To Merge`)

| Repository & PR | Title | Status |
| --- | --- | --- |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | Normalize client think-off fields (`thinking: false`, `enable_thinking: false`, `effort="none"`) across Jinja/TMLv0/DeepSeek templates (8/8 compliance) | **Ready To Merge** |
| [`NVIDIA/hyperflare-inference#766`](https://github.com/NVIDIA/hyperflare-inference/pull/766) | Design A mixed-grammar pipelining with O(1) TTL-bounded drain memoization & `Lifecycle.tla` proof | **Ready To Merge** |
| [`local-inference-lab/hyperflare-recipes#336`](https://github.com/local-inference-lab/hyperflare-recipes/pull/336) | Supply representative `benchmark_call` in `PreparedFusedSwiGLUDown` (unblocks `--prefill-chunk-size 8192` SM121 tuning) | **Ready To Merge** |
| [`local-inference-lab/flashinfer#397`](https://github.com/local-inference-lab/flashinfer/pull/397) | Narrow speculative `w4a16` packed-route CSF programs via `Plan._active_compile_jobs` (fixes `speculative4x8` residency failure on SM121) | **Ready To Merge** |

## Local Patches in This Directory

- **`hyperflare-inference-m101-vtd-and-hooks.patch`**: Ports per-position 3D speculative grammar masks (`#794`, `SPECULATIVE_GRAMMAR_MASK = 48`, `SPECULATIVE_GRAMMAR_COUNT = 49`), survival prefix truncation, VTD-aware adaptive width capping, `ReadbackCopyBatch` `draft_tokens` coalescing, plus `FLARE_ALLOW_GREEDY=1` and `FLARE_CHAT_TEMPLATE_OVERRIDE` hooks onto `v0.7.4`.
- **`hyperflare-recipes-m101-vtd-dflash2.patch`**: Implements `PreparedVtdDFlash2Round` (Verify-Then-Draft DFlash2 `w=8` with 21 KB sparse support cache, 3D speculative grammar mask wiring, and unmasked Phase-B drafting hooks in `draft_sampling.py` for both `PreparedDraftDistribution` and `fused_selector_draft_walk`).
- **`hyperflare-recipes-pr336-swiglu-down-bench.patch`**: Standalone patch of `local-inference-lab/hyperflare-recipes#336` for offline builds.
