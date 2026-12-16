<div align="center">

<img src="assets/hyperflare-m13-benchmark-card.png" alt="GLM-5.3-Flash NVFP4 on 2x DGX Spark — Hyperflare m13 Decode & Production Benchmark" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--128-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Target%20Weights-100%25%20Unmodified%20NVFP4-10b981?style=for-the-badge)](#what-makes-m13-tick)
[![Drafter](https://img.shields.io/badge/Speculation-MXFP8%20DFlash2%20w%3D8%20%2B%20TP2%20Grammar-8b5cf6?style=for-the-badge)](#how-fast-is-it-in-practice)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%20~8M%20Hot%20KV%20%282.10M%20Co--Hosted%29-06b6d4?style=for-the-badge)](#architecture--128-gib-memory-budget)
[![Status](https://img.shields.io/badge/Qualification-TP2%20Unqualified-f59e0b?style=for-the-badge)](#hardware--model-compatibility)
[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/nepenth)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Production-hardened, lossless 4-bit NVFP4 serving recipe for GLM-5.3-Flash on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over 200GbE ConnectX-7 RoCEv2 — running <code>hyperflare-m13</code>.</strong><br />
  51.4 → 89.1 tok/s decode (c=1→4) · 82.9 tok/s constrained JSON (24/24 strict) · 90.7 Code / 176.7 Count C4 · 2,742 tok/s 64k prefill · 54.3 ms <code>/v1/decisions</code> (1.78×) · <strong>90/100</strong> (11/16 categories at 100/100) on 109-scenario <code>tool-eval-bench</code> Hard Mode.
</p>

[Tool-Eval-Bench](#-tool-eval-bench-109-scenarios--hard-mode) ·
[How Fast In Practice](#-how-fast-is-it-in-practice) ·
[Progression](#-progression-m5--m13) ·
[Architecture & Memory](#-architecture--128-gib-memory-budget) ·
[Quick Start](#-quick-start) ·
[Upstream PRs](#-upstream-contributions) ·
[AGENTS.md](AGENTS.md)

</div>

---

## 🧪 `tool-eval-bench` (109 Scenarios · Hard Mode · `llama-benchy` · DFlash)

Verified on an isolated, idle 2× DGX Spark cluster (`hyperflare-m13`, `tool-eval-bench v3.3.1`, `seed 42`, `100%` completion, `0` timeouts/errors, `doctor` **5/5 PASS** with `10.7×` KV cache speedup):

<p align="center">
  <img src="assets/tool-eval-bench-m13.png" alt="tool-eval-bench v3.3.1 full 109-scenario Hard Mode and llama-benchy results card for Hyperflare m13" width="100%" />
</p>

- **Tool Calling (`109` scenarios, A–P incl. 40 Hard Mode):** **`90/100`** overall (**`196/218` points**, **`93` pass / `10` partial / `6` fail**, Deployability `71/100`), with **11 of 16 categories at `100/100`**, **`100`** Toolset Scale (`L`), **`95`** Context & State (`I`), and **`90`** Hard Mode (`P`).
  - **Scoring note (Category K & merged `#391`):** Our upstream weather-field fix ([`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391)) is now merged in `v3.3.1`, eliminating the `TC-25`/`TC-37`/`TC-41`/`TC-42` false-fails and lifting the score from `88` → **`90/100`** (`10` → `6` fails). The remaining Category K misses (`TC-34`, `TC-59`, `TC-98`) reflect our **abliterated checkpoint** (`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`), which triggers the automatic safety rating cap; drop in stock [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local) on the identical `m13` stack if strict refusal boundaries are required.
- **Throughput (`llama-benchy`, `pp2048 tg128`):** **`51.4 tok/s`** (`c=1`) → **`64.3`** (`c=2`) → **`88.9 tok/s`** (`c=4`, `24.4/req`) at `d0`; **`2,286 tok/s`** prefill / **`89.1 tok/s`** `c=4` decode at `d4096`; **`2,480 tok/s`** prefill / **`83.1 tok/s`** `c=4` decode at `d8192`.
- **DFlash Speculative Acceptance (`--spec-bench`, `d0..8K`):** Up to **`72.7 eff tok/s` (`α = 78.4%`, `τ = 5.8`)** on `structured @ 4K` (`72.3 eff tok/s` @ `8K`) and **`54.9 eff tok/s` (`α = 53.0%`, `τ = 4.5`)** on `code @ 4K`.

---

## ⚡ How Fast Is It in Practice?

Most speculative-decoding setups **collapse to single-token decode (~25 tok/s)** — or corrupt grammar state under concurrency — the moment you enable `response_format={"type": "json_object"}` or strict tool schemas. **`hyperflare-m13`** keeps full `w=8` DFlash2 speculation active across TP=2 with **100% unmodified 4-bit NVFP4 target weights**:

<p align="center">
  <img src="assets/streaming-demo.svg" alt="Real-time wall-clock constrained JSON streaming comparison: 26.37 tok/s vs 82.9 tok/s on hyperflare-m13" width="100%" />
</p>

| Real-World Workload | Live **`m13`** Performance (`TP2 Unqualified`) |
| :--- | :--- |
| **Strict `json_object` / `json_schema` (`C=1`)** | **`82.9 tok/s`** `json_object` (`3.14×` vs `w=1`) · **`64.5 tok/s`** Consolidation JSON (`24/24` strict exactness, `4.5 µs`/rnd grammar wait) |
| **Streaming Prose sweep (`256 tok`, thinking on)** | **`47.9`** (`×1`, `87.6 ms` TTFT) · **`65.9`** (`×2`, `+29.6%`) · **`84.5 tok/s`** (`×4`, `42.3`/Spark) |
| **4 parallel coding agents (`1k` / `8k` context)** | **`90.70`** (`54.0` C1) / **`85.43 tok/s`** aggregate (`#1 all-time`) |
| **Structured Count decode (`C=1` / `C=4` burst)** | **`101.38`** / **`176.73 tok/s`** (`+46.6%` on eval harness, zero `8k→1k` lockout) |
| **Batched `/v1/decisions` & `/v1/systemone` (8q, ~2.6k tok)** | **`54.3 ms`** (`1.78×`) / **`56.0 ms`** (`1.70×`) warm median · exact 5-decimal parity |
| **Cold 32k / 64k prefill & warm 64k restore** | **`2,669`** (`11.84 s`) / **`2,742 tok/s`** (`22.59 s`, `#1`) · **`140–168 ms`** warm ZKV1 hit (`160×`) |
| **Interactive chat under 2× 34k cold prefills** | **`123.8 ms` ITL p95** (`107.4 ms` mean, `41.48 s` wall, `0.1 ms` p50 — **`-91.5%`** vs `v0.5.0`) |

---

## 📈 Progression (`m5` → `m13`)

Every release was evaluated on an isolated loopback serve (`127.0.0.1:8011`) under identical harness conditions:

<p align="center">
  <img src="assets/progression-chart.svg" alt="Progression chart across m5, m9.1-df2, m10.1-vtd, m12, and live hyperflare-m13" width="100%" />
</p>

| Metric (`TP2 Unqualified`) | `m5` | `m9.1-dflash2` | `m10.1-vtd` | `m12` | **`m13` (Live)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 74.27 | 76.59 | 76.9–81.1 | **`82.91`** (`#1`, `24/24` strict) |
| **Code 1k / 8k C4 Aggregate** (`tok/s`) | 73.1 / 54.7 | 76.9 / 52.8 | 77.2 / 79.9 | 86.2 / 85.9 | **`90.7` (`#1`) / `85.4`** |
| **Prose 1k / 8k C4 Aggregate** (`tok/s`) | 59.1 / 50.1 | 62.0 / 47.7 | 62.4 / 69.6 | 67.3 / 71.0 | **`71.4` (`#1`) / `74.5` (`#1`)** |
| **Count 1k C1 / C4 Burst** (`tok/s`) | 85.1 / 159.4 | 90.5 / 164.1 | 94.0 / 172.9 | 102.0 / 177.0 | **`101.4 / 176.7`** |
| **32k / 64k Cold Prefill** (`tok/s`) | 2,184 / 2,406 | 2,340 / 2,445 | 2,357 / 2,692 | 2,663 / 2,615 | **`2,669 / 2,742`** (`#1` 64k) |
| **64k Warm Prefix Hit** (`ms`) | 219 | 210 | 205 | 205 | **`140–168`** (`-32%` vs `m12`) |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 168.6 | 129.6 | 122.4 | **`123.8`** (`41.5 s` wall `#1`) |
| **`tool-eval-bench` Hard Mode** (`109` sc.) | — | — | — | `88/100` (`10` fail) | **`90/100`** (`6` fail, `11/16 @ 100`) |
| **KL Canary Top-1 / Hard Gates** | — | `96%` / `100%` | `100%` / `100%` | `96%` / `100%` | **`100%` (`25/25`) / `100%`** |

Full raw tables (including all 16 `tool-eval-bench` categories, `llama-benchy` grid, 9-cell DFlash `spec-bench`, Lane 6 collision, and `spark-eval v2.1` lanes) live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## 🏗️ Architecture & 128 GiB Memory Budget

<p align="center">
  <img src="assets/prefill-kv-architecture.svg" alt="2x DGX Spark / GB10 Architecture and 128 GiB Unified Memory Budget for Hyperflare m13" width="100%" />
</p>

### Hardware & Model Compatibility

> **Qualification Note:** All Hyperflare `GLM-5.3-Flash` TP2 runs on 2× GB10 are explicitly labeled **TP2 unqualified** (custom dual-Spark production tuning beyond upstream's baseline matrix).

- **Nodes & Interconnect:** 2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121, 128 GiB unified RAM / 273 GB/s per node = 546 GB/s aggregate) over dual-rail 200GbE ConnectX-7 RoCEv2 (native per-HCA GID auto-discovery).
- **Models:** [`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`](https://huggingface.co/DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated) (**100% unmodified 4-bit NVFP4**), drop-in compatible with stock [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local).
- **Hot KV & Co-Hosting:** `--memory-limit -14G --kv-cache-limit 2097152` intentionally caps hot GPU KV at **`6.4 GiB` (`2.10M` tokens, `59` slots)** so both nodes can co-host a live 9B-NVFP4 voice stack (`~8.5–10.1 GiB`/node) with **`8.3–8.8 GiB` `MemAvailable`** free. On a **dedicated** 2× Spark LLM cluster (`--memory-limit -7G` to `-4G`, no `--kv-cache-limit`), the same config scales to **`~7.2M–8.2M` hot GPU KV tokens** (`~338k tok/GiB`) before touching the `50 GiB` local NVMe ZKV1 cache. *(Start `flare-rank1` + `flare-cluster` before co-hosted GPU services so Flare claims its KV pool first.)*

### What Makes `m13` Tick

1. **RoCE One-Shot CuTe Sync (`#1146`) + Prefill Microbatch Pipelining (`#299`):** Delivers `2,742 tok/s` 64k cold prefill, `90.7 tok/s` Code 1k C4, `3.5×` faster Lane 6 JSON collision (`22.7 s` vs `79.6 s`), and `30.1 s` warm boot from local NVMe.
2. **Option-A In-Graph TP2 Grammar Broadcast (`#1008` + `recipes#345`) + `#928` Multi-Stratum Cost:** Rank-0-authoritative `PreparedBroadcast` inside `PreparedVocabularySoftmax` unlocks **`82.9 tok/s`** constrained JSON (`4.5 µs`/rnd grammar wait, `24/24` strict schema) while merged `#928` eliminates `8k→1k` draft-width lockouts.
3. **Batched `/v1/decisions` & `/v1/systemone` (`#1021` + `#1163`):** Wave-0 prefix seeding + `max_active` batching + pass-1 skip and shared-prefix tokenization cut 8-question rubric latency from `96.8 ms` → **`54.3 ms`** (`1.78×`) and `95.2 ms` → **`56.0 ms`** (`1.70×`) with `0.0` probability delta.
4. **MXFP8-Only DFlash2 Drafter + NVFP4 Draft Head + Fused SM121 KDA + Hardened Think-Off (`#880`):** Cuts drafter bandwidth with zero target-weight compromise and `8/8` wire-level `reasoning_tokens == 0` (including `chat_template_kwargs: {"thinking": false}`) under `templates/glm53-thinkoff-marked.jinja`.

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
| [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391) | 🎉 **Merged** | Accept observed `feels_like` / `dew_point` weather fields in `TC-25`, `TC-37`, `TC-41`, and `TC-42` (shipped in `v3.3.1`) |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | ✅ **Ready To Merge** | Hardened symmetric `thinking` / `enable_thinking` normalization (`8/8` probes + `chat_template_kwargs.thinking` + `/tokenize` parity) |
| [`NVIDIA/hyperflare-inference#954`](https://github.com/NVIDIA/hyperflare-inference/pull/954) | ✅ **Ready To Merge** | RoCE `b12x` dependencies & materialized program loading in `_PreparedRoce` |
| [`NVIDIA/hyperflare-inference#1155`](https://github.com/NVIDIA/hyperflare-inference/pull/1155) | ✅ **Ready To Merge** | Fix `aarch64` Linux `cargo test` duplicate `Stream::raw_handle` build break on `main` |
| [`NVIDIA/hyperflare-inference#1163`](https://github.com/NVIDIA/hyperflare-inference/pull/1163) | 🔄 **In Review** | Skip redundant pass-1 render and reuse shared `RenderedPrefix` in `/v1/decisions` & `/v1/systemone` prompt prep |

---

## 📂 Repository Map

```text
glm-5.3-flash-dgx-spark/
├── AGENTS.md                        # Concise context, invariants & verification commands for coding agents
├── assets/                          # m13 benchmark card, tool-eval-bench card & updated m13 dark-mode SVGs
├── benchmarks/                      # Reproducible OpenAI-compatible benchmark & think-off probe scripts
├── docs/                            # BUILD.md (stack build/export) & BENCHMARKS.md (full raw suites)
├── patches/                         # Local delta patches + upstream PR provenance index
├── profiles/                        # Drop-in llm-switch profiles (m13 live + m12 / m10.1-vtd rollback)
├── scripts/                         # build-stack.sh, export-core.sh, and structural privacy scanner
├── systemd/                         # Sanitized production systemd units (flare-cluster & flare-rank1)
└── templates/                       # Hardened glm53-thinkoff-marked.jinja chat template
```

- **Related:** [`nepenth/spark-llm-recipes`](https://github.com/nepenth/spark-llm-recipes) (multi-model cluster history `m1` → `m13`) · [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch) (dual-Spark `systemd` profile switcher)

---

<div align="center">
  <sub>Licensed under <a href="LICENSE">Apache 2.0</a> · Built and verified on dual NVIDIA DGX Spark / GB10 (SM121) hardware · Support: <a href="https://github.com/sponsors/nepenth">GitHub Sponsors</a> · <a href="https://ko-fi.com/nepenth">Ko-fi</a> · <a href="https://buymeacoffee.com/nepenth">Buy Me a Coffee</a></sub>
</div>
