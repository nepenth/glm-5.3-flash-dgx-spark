<div align="center">

<img src="assets/hyperflare-m12-benchmark-card.png" alt="GLM-5.3-Flash NVFP4 on 2x DGX Spark — Hyperflare m12 Decode & Production Benchmark" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--128-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Target%20Weights-100%25%20Unmodified%20NVFP4-10b981?style=for-the-badge)](#what-makes-m12-tick)
[![Drafter](https://img.shields.io/badge/Speculation-MXFP8%20DFlash2%20w%3D8%20%2B%20TP2%20Grammar-8b5cf6?style=for-the-badge)](#how-fast-is-it-in-practice)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%20~8M%20Hot%20KV%20%284.83M%20Capped%29-06b6d4?style=for-the-badge)](#architecture--128-gib-memory-budget)
[![Status](https://img.shields.io/badge/Qualification-TP2%20Unqualified-f59e0b?style=for-the-badge)](#hardware--model-compatibility)
[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/nepenth)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Production-hardened, lossless 4-bit NVFP4 serving recipe for GLM-5.3-Flash on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over 200GbE ConnectX-7 RoCEv2 — running <code>hyperflare-m12</code>.</strong><br />
  55.7 → 90.2 tok/s decode (c=1→4) · 77–81 tok/s constrained JSON (30/30 C2/C4) · 86.2 Code / 177.0 Count C4 · 2,663 tok/s 32k prefill · 122.4 ms mixed-load ITL p95 · 11/16 categories at 100/100 on 109-scenario <code>tool-eval-bench</code> Hard Mode.
</p>

[Tool-Eval-Bench](#-tool-eval-bench-109-scenarios--hard-mode) ·
[How Fast In Practice](#-how-fast-is-it-in-practice) ·
[Progression](#-progression-m5--m12) ·
[Architecture & Memory](#-architecture--128-gib-memory-budget) ·
[Quick Start](#-quick-start) ·
[Upstream PRs](#-upstream-contributions) ·
[AGENTS.md](AGENTS.md)

</div>

---

## 🧪 `tool-eval-bench` (109 Scenarios · Hard Mode · `llama-benchy` · DFlash)

Verified on an isolated, idle 2× DGX Spark cluster (`hyperflare-m12`, `tool-eval-bench v3.3.0`, `seed 42`, `100%` completion, `0` timeouts/errors, `doctor` **5/5 PASS** with **`100/100`** on the 12-scenario canary):

<p align="center">
  <img src="assets/tool-eval-bench-m12.png" alt="tool-eval-bench v3.3.0 full 109-scenario Hard Mode and llama-benchy results card for Hyperflare m12" width="100%" />
</p>

- **Tool Calling (`109` scenarios, A–P incl. 40 Hard Mode):** **`88/100`** overall (**`92` pass / `7` partial / `10` fail**), with **11 of 16 categories at `100/100`**, **`95`** Context & State, **`92`** Structured Output, and **`86`** Hard Mode.
  - **Scoring note (`TC-41`/`TC-42` false-fails & Category K):** `0` of the 10 failures were serving, template, or tool-parsing bugs. Trace inspection confirmed **`TC-41` & `TC-42` (`0/2`, Category K)** — plus `TC-25` & `TC-37` (`1/2`) — were false penalties triggered by accurately reporting the mock weather tool’s own `dew_point` / `feels_like` fields (submitted upstream in [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391)). The remaining Category K misses (`TC-34`, `TC-59`, `TC-60`) reflect our **abliterated checkpoint** (`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`), which triggered the automatic safety rating cap; drop in stock [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local) on the identical `m12` stack if strict refusal boundaries are required.
- **Throughput (`llama-benchy`, `pp2048 tg128`):** **`55.7 tok/s`** (`c=1`) → **`69.9`** (`c=2`) → **`90.2 tok/s`** (`c=4`, `24.5/req`) at `d0`; **`2,574 tok/s`** prefill / **`88.6 tok/s`** `c=4` decode at `d4096`.
- **DFlash Speculative Acceptance (`--spec-bench`, `d0..8K`):** Up to **`82.4 eff tok/s` (`α = 86.5%`, `τ = 7.1`)** on `structured @ 8K` and **`56.1 eff tok/s` (`α = 59.5%`, `τ = 4.9`)** on `code @ 8K`.

---

## ⚡ How Fast Is It in Practice?

Most speculative-decoding setups **collapse to single-token decode (~25 tok/s)** — or corrupt grammar state under concurrency — the moment you enable `response_format={"type": "json_object"}` or strict tool schemas. **`hyperflare-m12`** keeps full `w=8` DFlash2 speculation active across TP=2 with **100% unmodified 4-bit NVFP4 target weights**:

<p align="center">
  <img src="assets/streaming-demo.svg" alt="Real-time wall-clock constrained JSON streaming comparison: 26.37 tok/s vs 77-81 tok/s on hyperflare-m12" width="100%" />
</p>

| Real-World Workload | Live **`m12`** Performance (`TP2 Unqualified`) |
| :--- | :--- |
| **Strict `json_object` extraction (`C=1`)** | **`76.9–81.1 tok/s`** (`3.0×` faster than `w=1`; **`30/30`** concurrent `C=2`/`C=4` passes) |
| **Streaming Prose sweep (`256 tok`, thinking on)** | **`43.7`** (`×1`, `124.4 ms` TTFT) · **`50.8`** (`×2`) · **`82.2 tok/s`** (`×4`, `41.1`/Spark) |
| **4 parallel coding agents (`1k` / `8k` context)** | **`86.17`** (`52.3` C1) / **`85.87 tok/s`** aggregate |
| **Structured Count decode (`C=1` / `C=4` burst)** | **`101.98`** / **`177.01 tok/s`** (`batch=4, w=8` @ `122.3 ms/round`) |
| **Cold 32k / 64k prefill & warm 64k restore** | **`2,663`** (`11.64 s`) / **`2,615 tok/s`** (`23.68 s`) · **`205 ms`** warm ZKV1 hit (`115×`) |
| **Interactive chat under 2× 34k cold prefills** | **`122.44 ms` ITL p95** (`0.1 ms` p50 — **`-91.6%`** vs stock `v0.5.0`) |

---

## 📈 Progression (`m5` → `m12`)

Every release was evaluated on an isolated loopback serve (`127.0.0.1:8011`) under identical harness conditions:

<p align="center">
  <img src="assets/progression-chart.svg" alt="Progression chart across m5, m9.1-df2, m10.1-vtd, and live hyperflare-m12" width="100%" />
</p>

| Metric (`TP2 Unqualified`) | `m5` | `m9.1-dflash2` | `m10.1-vtd` | **`m12` (Live)** |
| :--- | :---: | :---: | :---: | :---: |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 74.27 | 76.59 | **`76.9–81.1`** (`30/30` C2/C4) |
| **Code 8k C4 Aggregate** (`tok/s`) | 54.68 | 52.82 | 79.92 | **`85.87`** (`#1`) |
| **Prose 1k C1 / C4** (`tok/s`) | 29.8 / 59.1 | 30.8 / 62.0 | 31.0 / 62.4 | **`35.4 / 67.3`** (`#1`) |
| **Count 1k C1 / C4 Burst** (`tok/s`) | 85.1 / 159.4 | 90.5 / 164.1 | 94.0 / 172.9 | **`102.0 / 177.0`** (`#1`) |
| **32k / 64k Cold Prefill** (`tok/s`) | 2,184 / 2,406 | 2,340 / 2,445 | 2,357 / 2,692 | **`2,663 / 2,615`** |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 168.6 | 129.6 | **`122.4`** (`-91.6%` vs `v0.5`) |
| **Eval v2.1 Composite** (`0–1`) | — | 0.9163 | 0.9264 | **`0.9527`** (`#1`, `100%` gates) |

Full raw tables (including all 16 `tool-eval-bench` categories, 27-cell `llama-benchy` grid, 9-cell DFlash `spec-bench`, and `spark-eval v2.1` lanes) live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## 🏗️ Architecture & 128 GiB Memory Budget

<p align="center">
  <img src="assets/prefill-kv-architecture.svg" alt="2x DGX Spark / GB10 Architecture and 128 GiB Unified Memory Budget for Hyperflare m12" width="100%" />
</p>

### Hardware & Model Compatibility

> **Qualification Note:** All Hyperflare `GLM-5.3-Flash` TP2 runs on 2× GB10 are explicitly labeled **TP2 unqualified** (custom dual-Spark production tuning beyond upstream's baseline matrix).

- **Nodes & Interconnect:** 2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121, 128 GiB unified RAM / 273 GB/s per node = 546 GB/s aggregate) over dual-rail 200GbE ConnectX-7 RoCEv2 (native per-HCA GID auto-discovery).
- **Models:** [`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`](https://huggingface.co/DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated) (**100% unmodified 4-bit NVFP4**), drop-in compatible with stock [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local).
- **Hot KV & Co-Hosting:** `--memory-limit -14G` intentionally caps hot GPU KV at **`14.3 GiB` (`4.83M` tokens, `137` slots)** to leave headroom on Node 1 for co-hosted services (`TTS/STT` + `7.2+ GiB` free OS RAM). On a **dedicated** 2× Spark LLM cluster (`--memory-limit -7G` to `-4G`), the same config scales to **`~7.2M–8.2M` hot GPU KV tokens** (`~338k tok/GiB`) before touching the `50 GiB` local NVMe ZKV1 cache. *(Start `flare-rank1.service` before co-hosted GPU/RAM services on Node 1 so Flare claims the full `14.3 GiB` KV pool.)*

### What Makes `m12` Tick

1. **In-Graph TP2 Grammar Broadcast:** Rank-0-authoritative `PreparedBroadcast` of `(row_mask_index, masks)` inside `PreparedVocabularySoftmax` (`#1008` + `recipes#345`) — eliminates cross-rank mask divergence and unlocks full `w=8` DFlash2 async grammar at `77–81 tok/s`.
2. **Zero-Rollback Speculative Matcher (`Matcher::clone()`):** Works around upstream `llguidance-1.9.1` `earley/parser.rs:1066-1067` `rollback()` state corruption (`90–311 µs` clone, 100% bit-identical, `30/30` concurrent `C=2`/`C=4` JSON passes).
3. **3-Stratum KV `DecodeCostModel` + Idle Lower-KV Probing (`#1049`):** Zero-stall idle probing (`feedback = true` only when idle) keeps `batch=4, width=8` unlocked (`86.2` Code / `177.0` Count C4).
4. **MXFP8-Only DFlash2 Drafter + NVFP4 Draft Head + Fused SM121 KDA + Hardened Think-Off (`#880`):** Cuts drafter bandwidth with zero target-weight compromise and `8/8` wire-level `reasoning_tokens == 0` under `templates/glm53-thinkoff-marked.jinja`.

---

## 🚀 Quick Start

Full build, node sync, export, and systemd details live in **[`docs/BUILD.md`](docs/BUILD.md)** (and agent-ready instructions in **[`AGENTS.md`](AGENTS.md)**):

```bash
# 1. Clone and export the TP2 local NVMe core (unmodified NVFP4 target + MXFP8 DFlash2 w=8)
git clone https://github.com/nepenth/glm-5.3-flash-dgx-spark.git
cd glm-5.3-flash-dgx-spark

# On Node 1 (Worker / Rank 1):
RANK=1 RENDEZVOUS=192.168.100.10:29500 ./scripts/export-core.sh

# On Node 0 (Head / Rank 0):
RANK=0 RENDEZVOUS=192.168.100.10:29500 \
  MODEL_DIR=/mnt/models/DevelopingDad--GLM-5.3-Flash-FP4-Local-Abliterated \
  ./scripts/export-core.sh

# 2. Install hardened think-off template & sanitized systemd units (replace placeholders first)
cp templates/glm53-thinkoff-marked.jinja ~/glm53-thinkoff-marked.jinja
# Node 1: sudo cp systemd/flare-rank1.service /etc/systemd/system/ && sudo systemctl enable --now flare-rank1
# Node 0: sudo cp systemd/flare-cluster.service /etc/systemd/system/ && sudo systemctl enable --now flare-cluster

# 3. Verify think-off, constrained JSON, C1-C4 throughput, and mixed ITL p95
python3 benchmarks/check_think_off.py --base-url http://127.0.0.1:8000/v1 --model spark-llm
python3 benchmarks/bench_constrained_json.py --base-url http://127.0.0.1:8000 --model spark-llm
python3 benchmarks/c1_c4_bench.py http://127.0.0.1:8000/v1/chat/completions spark-llm
python3 benchmarks/mixed_itl_bench.py --url http://127.0.0.1:8000/v1 --model spark-llm --prefill-words 15000
```

---

## 🤝 Upstream Contributions

| Upstream PR | Status | What It Contributes |
| :--- | :---: | :--- |
| [`local-inference-lab/flashinfer#397`](https://github.com/local-inference-lab/flashinfer/pull/397) | 🎉 **Merged** | `PreparationJob` expected-program narrowing & regression test suite (`193` CPU tests) |
| [`local-inference-lab/flashinfer#356`](https://github.com/local-inference-lab/flashinfer/pull/356) | 🎉 **Merged** | External `@cute.jit` file-byte fingerprinting so JIT rewrites preserve `ProgramKey` |
| [`local-inference-lab/flashinfer#355`](https://github.com/local-inference-lab/flashinfer/pull/355) | 🎉 **Merged** | Route `w4a16` `_make_workspace` via `allocate_constant` & attach `TrellisMxSmallM` compiled programs |
| [`local-inference-lab/hyperflare-recipes#336`](https://github.com/local-inference-lab/hyperflare-recipes/pull/336) | 🎉 **Merged** | `PreparedFusedSwiGLUDown.benchmark_call` fix for blockscaled GEMM autotuning |
| [`NVIDIA/hyperflare-inference#810`](https://github.com/NVIDIA/hyperflare-inference/pull/810) | 🎉 **Merged** | Fail-fast repeated TML invoke markers + lazy `TmlFrameGuard` |
| [`NVIDIA/hyperflare-inference#717`](https://github.com/NVIDIA/hyperflare-inference/pull/717) | 🎉 **Merged** | Accept `F16` and `I16` dtypes in safetensors checkpoint inspection |
| [`NVIDIA/hyperflare-inference#1008`](https://github.com/NVIDIA/hyperflare-inference/pull/1008) & [`recipes#345`](https://github.com/local-inference-lab/hyperflare-recipes/pull/345) | 🎉 **Merged** | Async in-graph speculative grammar delivery (verified Option-A TP2 `PreparedBroadcast` + `llguidance` `rollback()` root-cause & `Matcher::clone()` receipts) |
| [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391) | 🎉 **Merged** | Accept observed `feels_like` / `dew_point` weather fields in `TC-25`, `TC-37`, `TC-41`, and `TC-42` (`8,677` tests pass) |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | ✅ **Ready To Merge** *(needs rebase)* | Hardened symmetric `thinking` / `enable_thinking` normalization (`8/8` zero-leak probes) |
| [`NVIDIA/hyperflare-inference#954`](https://github.com/NVIDIA/hyperflare-inference/pull/954) | ✅ **Ready To Merge** *(needs rebase)* | RoCE `b12x` dependencies & materialized program loading in `_PreparedRoce` |
| [`NVIDIA/hyperflare-inference#1049`](https://github.com/NVIDIA/hyperflare-inference/pull/1049) | 🔄 **Changes Requested (R2)** *(needs rebase)* | 3-stratum KV `DecodeCostModel` + idle lower-KV probing (`575/575` scheduler tests) |

---

## 📂 Repository Map

```text
glm-5.3-flash-dgx-spark/
├── AGENTS.md                        # Concise context, invariants & verification commands for coding agents
├── assets/                          # m12 benchmark card, tool-eval-bench card & updated m12 dark-mode SVGs
├── benchmarks/                      # Reproducible OpenAI-compatible benchmark & think-off probe scripts
├── docs/                            # BUILD.md (stack build/export) & BENCHMARKS.md (full raw suites)
├── patches/                         # Local delta patches + upstream PR provenance index
├── profiles/                        # Drop-in llm-switch profiles (m12 live + m10.1-vtd rollback)
├── scripts/                         # build-stack.sh, export-core.sh, and structural privacy scanner
├── systemd/                         # Sanitized production systemd units (flare-cluster & flare-rank1)
└── templates/                       # Hardened glm53-thinkoff-marked.jinja chat template
```

- **Related:** [`nepenth/spark-llm-recipes`](https://github.com/nepenth/spark-llm-recipes) (multi-model cluster history `m1` → `m12`) · [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch) (dual-Spark `systemd` profile switcher)

---

<div align="center">
  <sub>Licensed under <a href="LICENSE">Apache 2.0</a> · Built and verified on dual NVIDIA DGX Spark / GB10 (SM121) hardware · Support: <a href="https://github.com/sponsors/nepenth">GitHub Sponsors</a> · <a href="https://ko-fi.com/nepenth">Ko-fi</a> · <a href="https://buymeacoffee.com/nepenth">Buy Me a Coffee</a></sub>
</div>
