<div align="center">

<img src="assets/hyperflare-m12-sparkdash-card.png" alt="GLM-5.3-Flash NVFP4 on 2x DGX Spark — Hyperflare m12 Decode & Production Benchmark" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--128-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Target%20Weights-100%25%20Unmodified%20NVFP4-10b981?style=for-the-badge)](#why-lossless-nvfp4--tp2-async-grammar)
[![Drafter](https://img.shields.io/badge/Speculation-MXFP8%20DFlash2%20w%3D8%20%2B%20TP2%20Grammar-8b5cf6?style=for-the-badge)](#how-fast-is-it-in-practice)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%20~8M%20Hot%20KV%20%284.83M%20Capped%29-06b6d4?style=for-the-badge)](#architecture--128-gib-memory-budget)
[![Status](https://img.shields.io/badge/Qualification-TP2%20Unqualified-f59e0b?style=for-the-badge)](#hardware--model-compatibility)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Production-hardened, lossless 4-bit NVFP4 serving recipe for GLM-5.3-Flash on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over 200GbE ConnectX-7 RoCEv2 — now upgraded to <code>hyperflare-m12</code>.</strong><br />
  96.7% per-Spark parity vs 4× Spark 4-bit TP4 on upstream <code>sparkDash</code> · 77–81 tok/s constrained JSON (30/30 concurrent C2/C4) · 86.2 tok/s Code C4 · 177.0 tok/s Count C4 · 2,663 tok/s 32k prefill · 122.4 ms mixed-load ITL p95 · 0.9527 eval v2 (#1).
</p>

[sparkDash Benchmark](#-exact-sparkdash-decode-comparison) ·
[How Fast In Practice](#-how-fast-is-it-in-practice) ·
[Benchmarks & Progression](#-progression--verified-benchmarks) ·
[Architecture & Memory](#-architecture--128-gib-memory-budget) ·
[Community Comparison](#-community-comparison) ·
[Quick Start](#-quick-start) ·
[Upstream PRs](#-upstream-contributions)

</div>

---

## 📊 Exact `sparkDash` Decode Comparison

To compare apples-to-apples against community 4-bit `TensorFold` results, we cloned the exact upstream [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) (`v2.91.0`) harness and ran its unmodified `DecodeBench.js` (`Prose · 256 tok · thinking on · 1, 2, 4 conc`) against live **`hyperflare-m12`** on **2× DGX Spark (`TP=2`, `546 GB/s` aggregate LPDDR5X)**:

| Concurrency | 2× Spark **`hyperflare-m12`** (4-bit NVFP4) | **Per-Spark** (`m12`, ÷2) | 4× Spark 4-bit `TensorFold` Reference (`TP=4`) | **Per-Spark** (4× `TP=4`, ÷4) | Per-Spark Efficiency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **×1** | **`43.7 tok/s`** (`124.4 ms` TTFT) | **`21.9 tok/s`** | `98.9 tok/s` (`126 ms` TTFT) | `24.7 tok/s` | **88.4%** *(faster ×1 TTFT)* |
| **×2** | **`50.8 tok/s`** agg / `29.1` str (`653 ms` TTFT) | **`25.4 tok/s`** | `125.8 tok/s` agg / `65.9` str (`197 ms` TTFT) | `31.5 tok/s` | **80.8%** *(cold prefix-miss)* |
| **×4** | **`82.2 tok/s`** agg / `21.4` str (`861 ms` TTFT) | **`41.1 tok/s`** | `169.9 tok/s` agg / `45.0` str (`357 ms` TTFT) | `42.5 tok/s` | **96.7% — virtual dead heat** |

> **Methodology notes:** All streams completed `256/256` tokens cleanly using `sparkDash`’s post-first-token decode window. `m12`’s exported core enforces `temperature >= 0.95` (`top_k = null`), whereas TensorFold ran `temp 0.7 · top_k 20`, and our core intentionally caps `max_concurrency = 4` to preserve **`4.83M` hot GPU KV tokens** (up to `~8M` dedicated) on 2× 128 GiB unified RAM.

---

## ⚡ How Fast Is It in Practice?

Most speculative-decoding setups **collapse to single-token decode (~25 tok/s)** — or corrupt grammar state under concurrency — the moment you enable `response_format={"type": "json_object"}` or strict tool schemas.

**`hyperflare-m12`** combines **Option-A in-graph TP2 async grammar broadcast** (`PreparedBroadcast` inside `PreparedVocabularySoftmax`), a **zero-rollback speculative `llguidance` matcher (`Matcher::clone()`)**, and **adaptive 3-stratum KV cost-table probing (`PR #1049`)** with an **MXFP8-quantized 5-layer DFlash2 drafter + NVFP4 draft head**, keeping **100% unmodified 4-bit NVFP4 target weights**:

<p align="center">
  <img src="assets/streaming-demo.svg" alt="Real-time wall-clock constrained JSON streaming comparison: 26.37 tok/s vs 77-81 tok/s" width="100%" />
</p>

### What those numbers feel like on a real desk cluster

| Real-World Action | Wall-Clock / Throughput on **`m12`** | What It Replaces |
| :--- | :--- | :--- |
| **Strict `json_object` extraction (`C=1`)** | **`76.9–81.1 tok/s`** (**`30/30`** C2/C4 pass) | `26.4 tok/s` on non-grammar spec — **`3.0×` faster, zero corruptions** |
| **4 parallel 8k-context coding agents** | **`85.87 tok/s`** aggregate (`86.17` @ 1k) | `52.82 tok/s` on `m9.1` — **`+62.6%` throughput** |
| **Structured Count decode (`C=1` / `C=4` burst)** | **`101.98 tok/s`** / **`177.01 tok/s`** | `94.02` / `172.92` on `m10.1-vtd` — **`#1 all-time`** |
| **Cold 32k / 64k repository ingestion** | **`2,663 tok/s`** (`11.64 s`) / **`2,615 tok/s`** (`23.68 s`) | `2,184` / `2,406 tok/s` on `m5` — **`+21.9%` faster 32k** |
| **Warm 64k-token follow-up turn (prefix cache)** | **`205 ms`** (`115×` speedup, `58.0 tok/s` dec) | Re-prefilling 64k tokens (`23.68 s`) |
| **Interactive chat during 2× 34k cold prefills** | **`122.44 ms` ITL p95** (`0.1 ms` p50) | `1,453.3 ms` on stock `v0.5.0` — **`-91.6%` stall reduction** |
| **4-client production collision (64k + digest + 2× JSON)** | **`0` timeouts · `100%` pass** | `300 s` client timeouts & head-of-line lockups |

---

## 🎯 Hardware & Model Compatibility

> **Qualification Note:** All Hyperflare `GLM-5.3-Flash` TP2 runs on 2× GB10 are explicitly labeled **TP2 unqualified** (custom dual-Spark production tuning beyond upstream's baseline matrix).

| Component | Verified Spec |
| :--- | :--- |
| **Nodes** | **2× NVIDIA DGX Spark / ASUS Ascent GX10** (GB10 SM121, 128 GiB unified LPDDR5X / 123 GiB Linux usable per node, 273 GB/s per node = 546 GB/s aggregate) |
| **Interconnect** | **Dual-rail 200GbE ConnectX-7 RoCEv2** (direct QSFP link, native per-HCA GID auto-discovery — zero manual GID pinning) |
| **Primary Model** | [`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`](https://huggingface.co/DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated) (**100% unmodified NVFP4 target weights**) |
| **Drop-In Stock Model** | [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local) (identical NVFP4 tensor layout, DFlash2 drafter, and chat template — swap `MODEL_DIR` & `REPO_ID` in [`scripts/export-core.sh`](scripts/export-core.sh)) |
| **Runtime Storage** | **Zero NFS at runtime** — exported core + 50 GiB ZKV1 persistent prefix cache live on local NVMe on both nodes (`38.4 s` warm `systemd` boot) |
| **Co-Hosted Headroom** | Production systemd units intentionally cap KV with `--memory-limit -14G` so Node 1 can co-host a ~4.4 GiB local voice stack (`TTS/STT`) while keeping **`14.3 GiB` / `4.83M` hot GPU KV tokens** (`137` slots) and **`7.2+ GiB` free OS RAM**. On a **dedicated** 2× Spark LLM cluster (`--memory-limit -4G` to `-7G`), the same config scales to **`~7.2M–8.2M` hot GPU KV tokens (`~21–24 GiB`)** at GLM-5.3's measured `~338k tok/GiB` (matching the `7.39M` measured unconstrained on `m6.1`) |

---

## 📈 Progression & Verified Benchmarks

Every release in this stack was benchmarked on an isolated `127.0.0.1:8011` candidate port under identical greedy (`T=0.0`, think-off) harness conditions, followed by full multi-lane quality evaluation, top-5 logprob KL verification, and blind order-swapped pairwise judging.

<p align="center">
  <img src="assets/progression-chart.svg" alt="Progression chart across m5, m7rt-m6core, m9.1-dflash2, m10.0, and m10.1-vtd" width="100%" />
</p>

### Head-to-Head Throughput & Latency Table (`TP2 Unqualified`)

| Metric | `m5` (Baseline) | `m9.1-dflash2` | `m10.1-vtd` (Prior Live) | **`m12` (Promoted Live)** | Delta vs Prior Live (`m10.1-vtd`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 74.27 | 76.59 | **`76.9–81.1`** (`30/30` C2/C4) | **`+0.4%` to `+5.9%` (bug-free TP2)** |
| **Code 8k C4 Aggregate** (`tok/s`) | 54.68 | 52.82 | 79.92 | **`85.87`** | **`+7.4%` (`#1 all-time`)** |
| **Code 1k C1 / C4** (`tok/s`) | 48.2 / 73.1 | 50.28 / 76.91 | 54.10 / 77.23 | **`52.29` / `86.17`** | **`+11.6%` C4 (`#1 all-time`)** |
| **Prose 1k C1 / C4** (`tok/s`) | 29.8 / 59.1 | 30.80 / 61.95 | 31.00 / 62.43 | **`35.40` / `67.29`** | **`+14.2%` / `+7.8%` (`#1 all-time`)** |
| **Prose 8k C4 Aggregate** (`tok/s`) | 50.10 | 47.71 | 69.55 | **`71.04`** | **`+2.1%`** |
| **Count 1k C1 / C4 Burst** (`tok/s`) | 85.1 / 159.4 | 90.47 / 164.08 | 94.02 / 172.92 | **`101.98` / `177.01`** | **`+8.5%` / `+2.4%` (`#1 all-time`)** |
| **32k Cold Prefill** (`tok/s`) | 2,184 | 2,340 | 2,356.6 | **`2,663`** (`11.64 s`) | **`+13.0%` (`#1 all-time`)** |
| **64k Cold Prefill** (`tok/s`) | 2,406 | 2,445 | 2,692.1 | **`2,615`** (`23.68 s`) | `-2.9%` |
| **64k Warm Prefix Hit** (`ms`) | 219.4 | 209.5 | 205.3 | **`205`** (`58.0 tok/s` dec) | **`115×` vs cold** |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 168.60 | 129.64 | **`122.44`** (`0.1` p50) | **`-5.6%` (`-91.6%` vs v0.5)** |
| **Eval v2.1 Composite** (`0–1`) | — | 0.9163 | 0.9264 | **`0.9527`** (`0.9714` judge) | **`+0.0263` (`#1 all-time`)** |

### Quality & Lossless Verification

Because `m12` leaves **every single NVFP4 target weight untouched** and eliminates the `llguidance` rollback state corruption under concurrent grammar decoding, quality reached an **all-time high** across the full v2.1 suite:

- **Hard Protocol Gates:** **`100%` pass** (`tier1_protocol = 1.0`, `tier1_vision = 1.0`, `degeneration_clean = 1.0`, `lane6_c4_collision = 1.0`, `8/8` live think-off probes with **`0` reasoning tokens**).
- **Concurrent TP2 Grammar Torture (`C=2` & `C=4`, `json_object`):** **`30/30` pass (`0` failures)** across both lower-half and upper-half vocabulary tokens.
- **Eval v2.1 Composite Score:** **`0.9527`** (`#1 all-time`, up `+0.0263` over `m10.1-vtd` `0.9264`; `empirical = 0.9447`, `semantic_judge = 0.9714` tied `#1`, `L1 = 1.0`, `L2 = 0.9593`, `L3 = 1.0`, `L4 = 0.80`, `L5 = 1.0`).
- **Blind Order-Swapped Pairwise Judge (`grok-4.5` vs `m10.1-vtd`):** **`1W / 12T / 1L`** (`50%` exact parity).

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full lane breakdowns and how to reproduce every number with the scripts in [`benchmarks/`](benchmarks/).

---

## 🏗️ Architecture & 128 GiB Memory Budget

<p align="center">
  <img src="assets/prefill-kv-architecture.svg" alt="2x DGX Spark / GB10 Architecture and 128 GiB Unified Memory Budget" width="100%" />
</p>

### What Makes `m12` Tick

1. **Option-A Rank-0-Authoritative In-Graph TP2 Grammar Broadcast** (`PreparedBroadcast` inside `PreparedVocabularySoftmax`, building on `#1008` + `recipes#345`):
   - Broadcasts `(row_mask_index, masks)` from rank 0 directly inside the CUDA graph across TP=2 — eliminating cross-rank mask divergence and unlocking full `w=8` DFlash2 async grammar decoding at **`77–81 tok/s`**.
2. **Zero-Rollback Speculative Grammar Matcher (`Matcher::clone()`)**:
   - Root-caused a deterministic Earley parser state corruption bug in upstream `llguidance-1.9.1/src/earley/parser.rs:1066-1067` (`row_infos.truncate(self.num_rows())` before updating `token_idx` during `rollback()`). Speculating on `self.matcher.clone()` (`90–311 µs`, 100% bit-identical, zero `rollback()` calls) pushed concurrent `C=2`/`C=4` `json_object` torture tests to **`30/30` pass**.
3. **3-Stratum KV `DecodeCostModel` + Idle Lower-KV Probing (`#1049`)**:
   - Replaces unstratified decode cost tracking with KV-aware strata and zero-stall idle probing (`feedback = true` only when `self.submissions.is_empty()`), preventing `batch=4` from locking at `width=2` and unlocking **`86.2 tok/s`** Code C4 and **`177.0 tok/s`** Count C4 burst.
4. **MXFP8-Only DFlash2 Drafter + NVFP4 Draft Head + Fused SM121 KDA** (`FLARE_DFLASH2_ONLINE_MXFP8=1`, `--draft-head-quantization nvfp4`, `FLARE_GLM53_FUSED_KDA_SM121=1`):
   - Cuts drafter memory bandwidth without touching a single bit of the 4-bit NVFP4 target model weights.
5. **Hardened Think-Off Discipline (`#880` + `glm53-thinkoff-marked.jinja`) & 50 GiB Lossless ZKV1 NVMe Cache**:
   - Enforces `8/8` wire-level `reasoning_tokens == 0` under `thinking: false` / `enable_thinking: false`, survives restarts with `90s` graceful drain (`205 ms` warm 64k restore), and needs **zero runtime NFS**.
6. **Hot KV Sizing (`--memory-limit`) & Co-Hosting Headroom:**
   - Our `4.83M` (`14.3 GiB` / `137` snapshot slots) production figure is **intentionally constrained** by `--memory-limit -14G` to reserve room on Node 1 for a co-hosted ~4.4 GiB voice stack (`TTS/STT`) plus `7.2+ GiB` OS headroom.
   - Because GLM-5.3's compressed KV uses only **`~3.10 KB/token` (`~338k tokens/GiB`)**, relaxing `--memory-limit` on a **dedicated** 2× Spark LLM cluster unlocks substantially more hot GPU KV before even touching the `50 GiB` NVMe ZKV1 cache:
     - **`--memory-limit -14G` (co-hosted production, measured):** `14.3 GiB` → **`4.83M` hot GPU KV tokens** (`137` slots)
     - **`--memory-limit -7G` (dedicated conservative, projected from `338k tok/GiB`):** `~21.3 GiB` → **`~7.2M` hot GPU KV tokens**
     - **`--memory-limit -4G` (dedicated max, projected; `7.39M` measured unconstrained on `m6.1`):** `~24.3 GiB` → **`~8.2M` hot GPU KV tokens**
   - **Startup-ordering tip (co-hosted):** Start `flare-rank1.service` *before* co-hosted GPU/RAM services on Node 1 so `--memory-limit -14G` claims the full **`14.3 GiB` (`4.83M` tokens)** instead of shrinking to ~4.5 GiB under simultaneous startup (`~3.17×` more hot KV capacity).

---

## 🌍 Community Comparison

<p align="center">
  <img src="assets/community-comparison.svg" alt="Community comparison: lossless NVFP4 vs prior Flare, stock vLLM, and 2-3 bit EXL3 labs" width="100%" />
</p>

### Why Lossless NVFP4 + TP2 Async Grammar?

Aggressive 2–3 bit mixed quantizations and EXL3 recipes can post higher headline single-stream prose tok/s on dual DGX Sparks by shrinking memory reads — and 4× Spark (`TP=4`) clusters naturally double the raw memory bus (`1,092` vs `546 GB/s`). However, on **2× DGX Spark at true 4-bit**, `hyperflare-m12` delivers **96.7% of 4× Spark 4-bit TensorFold’s per-Spark decode efficiency at `×4`** while refusing to compromise on production agent workloads:

1. **Zero Sub-4-bit Weight Compromise:** Target weights stay **100% unmodified 4-bit NVFP4** (`composite_v2 = 0.9527` `#1 all-time`, `100%` hard gates).
2. **Real Structured-Output Speed:** **`76.9–81.1 tok/s`** under strict `json_object` grammars (`30/30` concurrent `C=2`/`C=4` passes) and **`85.9–86.2 tok/s`** on 4-stream coding — where real agent loops actually spend their wall clock.
3. **+74% More Hot GPU KV at 4-bit:** **`4.83M` hot GPU KV tokens** even when intentionally capped at `--memory-limit -14G` (vs `2.77M` published for 2× Spark `4bpw` EXL3; **`~7.2M–8.2M` hot GPU KV** on dedicated LLM clusters) + **`50 GiB` persistent ZKV1 NVMe prefix cache** (`205 ms` 64k warm hits) and **`122.4 ms` mixed-load ITL p95** under concurrent 34k cold prefills.

---

## 🚀 Quick Start

Full step-by-step instructions (including ABI-15 `flare_heliopause`, Python `.pth` wiring, bit-for-bit node tar-sync, and troubleshooting) live in **[`docs/BUILD.md`](docs/BUILD.md)**.

### 1. Build the `m10.1-vtd` Stack (on Node 0, then tar-sync to Node 1)

```bash
git clone https://github.com/nepenth/glm-5.3-flash-dgx-spark.git
cd glm-5.3-flash-dgx-spark

# Clones pinned upstream repos, merges Ready-To-Merge PRs, applies m10.1-vtd patches,
# builds flare-m10.1 release binary & ABI-15 flare_heliopause
./scripts/build-stack.sh
```

> Sync `${HOME}/src/hyperflare-m10` bit-for-bit to Node 1 before exporting so `source_identity()` matches across both ranks. See [`docs/BUILD.md`](docs/BUILD.md#step-2-sync-node-0--node-1).

### 2. Export the TP2 Local NVMe Core (Both Nodes)

```bash
# On Node 1 (Worker / Rank 1):
RANK=1 RENDEZVOUS=192.168.100.10:29500 ./scripts/export-core.sh

# On Node 0 (Head / Rank 0) — uses 100% unmodified NVFP4 target weights + MXFP8 DFlash2 w=8:
RANK=0 \
RENDEZVOUS=192.168.100.10:29500 \
MODEL_DIR=/mnt/models/DevelopingDad--GLM-5.3-Flash-FP4-Local-Abliterated \
REPO_ID=DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated \
./scripts/export-core.sh
```

*(For stock NVIDIA weights, simply pass `MODEL_DIR=/mnt/models/nvidia--GLM-5.3-Flash-FP4-Local` and `REPO_ID=nvidia/GLM-5.3-Flash-FP4-Local`.)*

### 3. Install Template & Systemd Units

```bash
# Copy hardened think-off chat template onto both nodes
cp templates/glm53-thinkoff-marked.jinja ~/glm53-c6-thinkoff-marked.jinja

# Edit placeholders (<user>, <CORE_REF>, <RENDEZVOUS_IP>) in systemd/*.service, then:
# Node 1: sudo cp systemd/flare-rank1.service /etc/systemd/system/ && sudo systemctl enable --now flare-rank1
# Node 0: sudo cp systemd/flare-cluster.service /etc/systemd/system/ && sudo systemctl enable --now flare-cluster
```

### 4. Verify & Benchmark Your Cluster

```bash
# Verify 8/8 think-off compliance (0 reasoning tokens + clean JSON)
python3 benchmarks/check_think_off.py --base-url http://127.0.0.1:8000/v1 --model spark-llm

# Verify 3D VTD constrained JSON speed (~76 tok/s expected)
python3 benchmarks/bench_constrained_json.py --base-url http://127.0.0.1:8000 --model spark-llm

# Run C1/C4 decode & 8k throughput suite
python3 benchmarks/c1_c4_bench.py http://127.0.0.1:8000/v1/chat/completions spark-llm

# Run mixed-load ITL p95 (2x streaming decodes overlapped with 2x 34k cold prefills)
python3 benchmarks/mixed_itl_bench.py --url http://127.0.0.1:8000/v1 --model spark-llm --prefill-words 15000
```

---

## 🤝 Upstream Contributions

We believe in pushing improvements back upstream rather than sitting on private forks:

| Upstream PR | Status | What It Contributes |
| :--- | :---: | :--- |
| [`local-inference-lab/flashinfer#397`](https://github.com/local-inference-lab/flashinfer/pull/397) | 🎉 **Merged** | `PreparationJob` expected-program narrowing & regression test suite (`193` CPU tests) |
| [`local-inference-lab/flashinfer#356`](https://github.com/local-inference-lab/flashinfer/pull/356) | 🎉 **Merged** | External `@cute.jit` file-byte fingerprinting so JIT rewrites preserve `ProgramKey` |
| [`NVIDIA/hyperflare-inference#810`](https://github.com/NVIDIA/hyperflare-inference/pull/810) | 🎉 **Merged** | Fail-fast repeated TML invoke markers + lazy `TmlFrameGuard` |
| [`NVIDIA/hyperflare-inference#1049`](https://github.com/NVIDIA/hyperflare-inference/pull/1049) | 🔄 **In Review (R2)** | 3-stratum KV `DecodeCostModel` + idle lower-KV probing (`575/575` scheduler + `100/100` sim tests) |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | ✅ **Ready To Merge** | Hardened symmetric `thinking` / `enable_thinking` normalization (`8/8` zero-leak probes) |
| [`NVIDIA/hyperflare-inference#954`](https://github.com/NVIDIA/hyperflare-inference/pull/954) | ✅ **Ready To Merge** | RoCE `b12x` dependencies & materialized program loading in `_PreparedRoce` |
| [`local-inference-lab/hyperflare-recipes#336`](https://github.com/local-inference-lab/hyperflare-recipes/pull/336) | ✅ **Ready To Merge** | `PreparedFusedSwiGLUDown.benchmark_call` fix for blockscaled GEMM autotuning |
| [`NVIDIA/hyperflare-inference#1008`](https://github.com/NVIDIA/hyperflare-inference/pull/1008) & [`recipes#345`](https://github.com/local-inference-lab/hyperflare-recipes/pull/345) | 🔬 **Receipts Posted** | Verified Option-A TP2 `PreparedBroadcast` async grammar + `llguidance` `rollback()` root-cause & `Matcher::clone()` fix |
| [`NVIDIA/hyperflare-inference#766`](https://github.com/NVIDIA/hyperflare-inference/pull/766) | 🔄 **Superseded** | Per-lane grammar barrier decoupling — superseded by upstream's native async in-graph grammar delivery (`#1008` + `recipes#345`) |

Full patch provenance and local delta diffs are indexed in [`patches/README.md`](patches/README.md).

---

## 📂 Repository Map

```text
glm-5.3-flash-dgx-spark/
├── assets/                          # Flagship m12 benchmark card PNG + dark-mode SVGs (charts, demo, architecture)
├── benchmarks/                      # Reproducible OpenAI-compatible benchmark & think-off probe scripts
├── docs/
│   ├── BUILD.md                     # End-to-end build, ABI-15, node sync, export & systemd guide
│   └── BENCHMARKS.md                # Full methodology, sparkDash DecodeBench.js & v2.1 speed/quality/pairwise tables
├── patches/                         # Exact local delta patches + upstream Ready-To-Merge PR index
├── profiles/                        # Drop-in llm-switch profiles (m12 live + m10.1-vtd rollback)
├── scripts/                         # build-stack.sh, export-core.sh, and structural privacy scanner
├── systemd/                         # Sanitized production systemd units (flare-cluster & flare-rank1)
└── templates/                       # Hardened glm53-thinkoff-marked.jinja chat template
```

### Related Repositories

- **[`nepenth/spark-llm-recipes`](https://github.com/nepenth/spark-llm-recipes)** — Multi-model DGX Spark cluster recipes, historical progression logs (`m1` → `m12`), and standby vLLM configs.
- **[`nepenth/llm-switch`](https://github.com/nepenth/llm-switch)** — Zero-drama profile switcher for managing Hyperflare & vLLM `systemd` clusters across dual-Spark nodes (compatible with [`profiles/glm53-abliterated-m12-tp2grammar-flare.conf`](profiles/glm53-abliterated-m12-tp2grammar-flare.conf)).

---

<div align="center">
  <sub>Licensed under <a href="LICENSE">Apache 2.0</a>. Built and verified on dual NVIDIA DGX Spark / GB10 (SM121) hardware.</sub>
</div>
