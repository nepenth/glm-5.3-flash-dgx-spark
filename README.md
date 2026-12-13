<div align="center">

<img src="assets/hero-scorecard.svg" alt="GLM-5.3-Flash NVFP4 on 2x DGX Spark — Hyperflare m10.1-vtd Scorecard" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--128-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Target%20Weights-100%25%20Unmodified%20NVFP4-10b981?style=for-the-badge)](#why-lossless-nvfp4--3d-vtd)
[![Drafter](https://img.shields.io/badge/Speculation-MXFP8%20DFlash2%20w%3D8%20%2B%203D%20VTD-8b5cf6?style=for-the-badge)](#how-fast-is-it-in-practice)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%20~8M%20Hot%20KV%20%284.84M%20Capped%29-06b6d4?style=for-the-badge)](#architecture--128-gib-memory-budget)
[![Status](https://img.shields.io/badge/Qualification-TP2%20Unqualified-f59e0b?style=for-the-badge)](#hardware--model-compatibility)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Production-hardened, lossless NVFP4 serving recipe for GLM-5.3-Flash on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over 200GbE ConnectX-7 RoCEv2.</strong><br />
  No 2-bit weight compromise · Full 3D VTD grammar-aware speculation · 2,692 tok/s 64k prefill · 129.6 ms mixed-load ITL p95 · 100% (25/25) KL top-1 parity.
</p>

[How Fast In Practice](#-how-fast-is-it-in-practice) ·
[Benchmarks & Progression](#-progression--verified-benchmarks) ·
[Architecture & Memory](#-architecture--128-gib-memory-budget) ·
[Community Comparison](#-community-comparison) ·
[Quick Start](#-quick-start) ·
[Upstream PRs](#-upstream-contributions)

</div>

---

## ⚡ How Fast Is It in Practice?

Most speculative-decoding setups **collapse to single-token decode (~25 tok/s)** the moment you turn on `response_format={"type": "json_object"}` or strict tool schemas — exactly the workloads real agent pipelines spend most of their time running.

**`hyperflare-m10.1-vtd`** combines **3D Valid-Token-Domain (VTD) grammar-aware DFlash2 (`w=8`)** with an **MXFP8-quantized 5-layer drafter + NVFP4 draft head**, keeping **100% unmodified NVFP4 target weights** while accelerating constrained JSON by **+190.4% (`2.90×`)** over non-VTD builds:

<p align="center">
  <img src="assets/streaming-demo.svg" alt="Real-time wall-clock constrained JSON streaming comparison: 26.37 tok/s vs 76.59 tok/s (2.90x faster)" width="100%" />
</p>

### What those numbers feel like on a real desk cluster

| Real-World Action | Wall-Clock Time on `m10.1-vtd` | What It Replaces |
| :--- | :--- | :--- |
| **Strict `json_object` extraction (200 tokens)** | **`2.61 s`** (`76.59 tok/s`) | `7.58 s` on non-VTD (`26.37 tok/s`) — **`2.90×` faster** |
| **4 parallel 8k-context coding agents** | **`79.92 tok/s`** aggregate (`~20 tok/s` each) | `52.82 tok/s` on `m9.1` — **`+51.3%` throughput** |
| **Cold 64k-token repository ingestion** | **`23.83 s`** (`2,692.1 tok/s`) | `26.67 s` on `m5` (`2,406 tok/s`) — **`#1 all-time`** |
| **Warm 64k-token follow-up turn (prefix cache)** | **`205.3 ms`** (`116×` speedup) | Re-prefilling 64k tokens (`23.83 s`) |
| **Interactive chat during 2× 34k cold prefills** | **`129.64 ms` ITL p95** (`0.1 ms` p50) | `1,453.3 ms` on stock `v0.5.0` — **`-91%` stall reduction** |
| **4-client production collision (64k + digest + 2× JSON)** | **`0` timeouts · `22.75 s` digest TTFT** | `300 s` client timeouts & head-of-line lockups |

---

## 🎯 Hardware & Model Compatibility

> **Qualification Note:** All Hyperflare `GLM-5.3-Flash` TP2 runs on 2× GB10 are explicitly labeled **TP2 unqualified** (custom dual-Spark production tuning beyond upstream's baseline matrix).

| Component | Verified Spec |
| :--- | :--- |
| **Nodes** | **2× NVIDIA DGX Spark / ASUS Ascent GX10** (GB10 SM121, 128 GiB unified LPDDR5X / 123 GiB Linux usable per node, 273 GB/s per node = 546 GB/s aggregate) |
| **Interconnect** | **Dual-rail 200GbE ConnectX-7 RoCEv2** (direct QSFP link, native per-HCA GID auto-discovery — zero manual GID pinning) |
| **Primary Model** | [`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`](https://huggingface.co/DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated) (**100% unmodified NVFP4 target weights**) |
| **Drop-In Stock Model** | [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local) (identical NVFP4 tensor layout, DFlash2 drafter, and chat template — swap `MODEL_DIR` & `REPO_ID` in [`scripts/export-core.sh`](scripts/export-core.sh)) |
| **Runtime Storage** | **Zero NFS at runtime** — exported core + 50 GiB ZKV1 persistent prefix cache live on local NVMe on both nodes (`38.8–40.7 s` cold `systemd` boot) |
| **Co-Hosted Headroom** | Production systemd units intentionally cap KV with `--memory-limit -14G` so Node 1 can co-host a ~4.4 GiB local voice stack (`TTS/STT`) while keeping **`14.3 GiB` / `4.84M` hot GPU KV tokens** and **`7.2+ GiB` free OS RAM**. On a **dedicated** 2× Spark LLM cluster (`--memory-limit -4G` to `-7G`), the same config scales to **`~7.2M–8.2M` hot GPU KV tokens (`~21–24 GiB`)** at GLM-5.3's measured `~338k tok/GiB` (matching the `7.39M` measured unconstrained on `m6.1`) |

---

## 📈 Progression & Verified Benchmarks

Every release in this stack was benchmarked on an isolated `127.0.0.1:8011` candidate port under identical greedy (`T=0.0`, think-off) harness conditions, followed by full multi-lane quality evaluation, top-5 logprob KL verification, and blind order-swapped pairwise judging.

<p align="center">
  <img src="assets/progression-chart.svg" alt="Progression chart across m5, m7rt-m6core, m9.1-dflash2, m10.0, and m10.1-vtd" width="100%" />
</p>

### Head-to-Head Throughput & Latency Table (`TP2 Unqualified`)

| Metric | `m5` (Baseline) | `m7rt-m6core` | `m9.1-dflash2` (Prior Live) | `m10.0` (No VTD) | **`m10.1-vtd` (Promoted Live)** | Delta vs Prior Live (`m9.1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 53.30 | 74.27 | 26.37 | **`76.59`** | **`+3.1%` (`+190.4%` vs non-VTD)** |
| **Code 8k C4 Aggregate** (`tok/s`) | 54.68 | 52.96 | 52.82 | 77.34 | **`79.92`** | **`+51.3%`** |
| **Prose 8k C4 Aggregate** (`tok/s`) | 50.10 | 49.40 | 47.71 | 74.68 | **`69.55`** | **`+45.8%`** |
| **Code 1k C1 / C4** (`tok/s`) | 48.2 / 73.1 | 49.0 / 74.8 | 50.28 / 76.91 | 52.94 / 77.66 | **`54.10` / `77.23`** | **`+7.6%` / `+0.4%`** |
| **Count 1k C1 / C4** (`tok/s`) | 85.1 / 159.4 | 88.2 / 161.0 | 90.47 / 164.08 | 93.49 / 172.09 | **`94.02` / `172.92`** | **`+3.9%` / `+5.4%`** |
| **TTFT 1k C1** (`ms`) | 561.0 | 534.0 | 512.0 | 503.1 | **`500.4`** | **`-2.3%`** |
| **32k Cold Prefill** (`tok/s`) | 2,184 | 2,291 | 2,340 | 2,640.3 | **`2,356.6`** | `+0.7%` |
| **64k Cold Prefill** (`tok/s`) | 2,406 | 2,465.9 | 2,445 | 2,522.2 | **`2,692.1`** | **`+10.1%` (`#1 all-time`)** |
| **64k Warm Prefix Hit** (`ms`) | 219.4 | 208.1 | 209.5 | 207.8 | **`205.3`** | **`-2.0%` (`116×` vs cold)** |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 196.5 | 168.60 | 138.2 | **`129.64`** | **`-23.1%` (`-91%` vs v0.5)** |
| **Lane 6 C=4 Collision 64k** (`s`) | — | — | 101.66 | 95.40 | **`92.97`** | **`-8.5%` (`100%` pass)** |
| **Full Speed Suite Wall** (`s`) | — | — | 208.58 | 212.14 | **`195.86`** | **`-6.1%` (`#1 all-time`)** |

### Quality & Lossless Verification

Because `m10.1-vtd` leaves **every single NVFP4 target weight untouched** and only accelerates the drafter + grammar mask + RoCE prefill pipeline, greedy outputs are mathematically lossless:

- **Hard Protocol Gates:** **`100%` pass** (`tier1_protocol = 1.0`, `tier1_vision = 1.0`, `degeneration_clean = 1.0`, `lane6_c4_collision = 1.0`, `8/8` think-off probes with **`0` reasoning tokens**).
- **KL Top-5 Logprob Canary (`T=0.0`):** **`25/25 = 100.0%` exact top-1 token agreement** (`mean_jsd = 0.0070`) vs baseline NVFP4.
- **Blind Order-Swapped Pairwise Judge (`grok-4.5`):** **`0W / 13T / 1L`** (`13/14` exact ties) against `m9.1-dflash2`, `composite_v2 = 0.9264` (`empirical = 0.9132`, `semantic = 0.9571`, `L1 = 1.0`, `L3 = 1.0`, `L5 = 1.0`).

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full lane breakdowns and how to reproduce every number with the scripts in [`benchmarks/`](benchmarks/).

---

## 🏗️ Architecture & 128 GiB Memory Budget

<p align="center">
  <img src="assets/prefill-kv-architecture.svg" alt="2x DGX Spark / GB10 Architecture and 128 GiB Unified Memory Budget" width="100%" />
</p>

### What Makes `m10.1-vtd` Tick

1. **3D Valid-Token-Domain (`VTD`) Speculative Grammar Masks** (`PreparedVtdDFlash2Round` + `#794` + VTD survival / width-cap / readback coalescing):
   - Applies grammar masks across all `w=8` candidate speculative positions in parallel inside the CUDA graph instead of falling back to `w=1` when `response_format` or structured JSON schemas are active.
2. **MXFP8-Only DFlash2 Drafter + NVFP4 Draft Head** (`FLARE_DFLASH2_ONLINE_MXFP8=1`, `--draft-head-quantization nvfp4`, `--mtp-draft-tokens 7`):
   - Cuts drafter memory bandwidth without touching a single bit of the NVFP4 target model weights, keeping 21 KB sparse cache overhead and `100%` greedy KL parity.
3. **ABI-15 Heliopause + `#299` RoCE 8k 2-Microbatch Prefill + `flashinfer#330` `tk=128` Wide LM Head**:
   - Pipelined 8,192-token prefill microbatches overlap dual-rail 200GbE ConnectX-7 RoCEv2 collectives with SM121 compute, pushing 64k cold prefill to **`2,692.1 tok/s`** while driving mixed-load ITL p95 down to **`129.64 ms`**.
4. **Hardened Think-Off Discipline (`#880` + `glm53-thinkoff-marked.jinja`)**:
   - Fixes the chat-template think-off leak where `thinking: false` / `enable_thinking: false` previously emitted stray reasoning tokens or glued CoT prose ahead of `json_object` responses (`8/8` wire-level `reasoning_tokens == 0`).
5. **50 GiB Lossless ZKV1 Persistent NVMe Prefix Cache + O(1) Drain Memo (`#766`)**:
   - Survives restarts with `90s` graceful drain (`--prefix-cache-drain-on-shutdown=90s`), `205.3 ms` warm 64k prefix hits, and **zero runtime NFS dependency**.
6. **Hot KV Sizing (`--memory-limit`) & Co-Hosting Headroom:**
   - Our `4.84M` (`14.3 GiB` / `137` snapshot slots) production figure is **intentionally constrained** by `--memory-limit -14G` to reserve room on Node 1 for a co-hosted ~4.4 GiB voice stack (`TTS/STT`) plus `7.2+ GiB` OS headroom.
   - Because GLM-5.3's compressed KV uses only **`~3.10 KB/token` (`~338k tokens/GiB`)**, relaxing `--memory-limit` on a **dedicated** 2× Spark LLM cluster unlocks substantially more hot GPU KV before even touching the `50 GiB` NVMe ZKV1 cache:
     - **`--memory-limit -14G` (co-hosted production, measured):** `14.3 GiB` → **`4.84M` hot GPU KV tokens** (`137` slots)
     - **`--memory-limit -7G` (dedicated conservative, projected from `338k tok/GiB`):** `~21.3 GiB` → **`~7.2M` hot GPU KV tokens**
     - **`--memory-limit -4G` (dedicated max, projected; `7.39M` measured unconstrained on `m6.1`):** `~24.3 GiB` → **`~8.2M` hot GPU KV tokens**
   - **Startup-ordering tip (co-hosted):** Start `flare-rank1.service` *before* co-hosted GPU/RAM services on Node 1 so `--memory-limit -14G` claims the full **`14.3 GiB` (`4.84M` tokens)** instead of shrinking to ~4.5 GiB under simultaneous startup (`~3.17×` more hot KV capacity).

---

## 🌍 Community Comparison

<p align="center">
  <img src="assets/community-comparison.svg" alt="Community comparison: m10.1-vtd lossless NVFP4 vs prior Flare, stock vLLM, and 2-3 bit EXL3 labs" width="100%" />
</p>

### Why Lossless NVFP4 + 3D VTD?

Aggressive 2–3 bit mixed quantizations and EXL3 recipes can post impressive headline prose tok/s on dual DGX Sparks by shrinking memory reads — and they are exciting research! However, for **production multi-agent workloads** (structured JSON extraction, tool calling, 64k+ context compaction, and multi-stream coding), those setups trade away three things we refused to compromise:

1. **Zero Quantization Degradation:** Target weights stay **100% unmodified NVFP4** (`25/25` `100%` KL top-1 parity — no long-CoT lexical drift).
2. **Real Structured-Output Speed:** **76.59 tok/s** under strict `json_object` grammars and **79.92 tok/s** on 4-stream 8k coding — where real agent loops actually spend their wall clock.
3. **Massive Prefix & Concurrency Headroom:** **`4.84M` hot GPU KV tokens** even when intentionally capped at `--memory-limit -14G` for co-hosted services (**`~7.2M–8.2M` hot GPU KV** on dedicated LLM clusters) + **`50 GiB` persistent ZKV1 NVMe prefix cache** (`205 ms` 64k warm hits) and **`129.6 ms` mixed-load ITL p95** under concurrent 34k cold prefills.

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
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | ✅ **Ready To Merge** | Hardened symmetric `thinking` / `enable_thinking` normalization (`8/8` zero-leak probes) |
| [`NVIDIA/hyperflare-inference#954`](https://github.com/NVIDIA/hyperflare-inference/pull/954) | ✅ **Ready To Merge** | RoCE `b12x` dependencies & materialized program loading in `_PreparedRoce` |
| [`local-inference-lab/hyperflare-recipes#336`](https://github.com/local-inference-lab/hyperflare-recipes/pull/336) | ✅ **Ready To Merge** | `PreparedFusedSwiGLUDown.benchmark_call` fix for blockscaled GEMM autotuning |
| [`NVIDIA/hyperflare-inference#766`](https://github.com/NVIDIA/hyperflare-inference/pull/766) | 🔄 **Superseded** | Per-lane grammar barrier decoupling — superseded by upstream's native async in-graph grammar delivery ([`#1008`](https://github.com/NVIDIA/hyperflare-inference/pull/1008) + [`recipes#345`](https://github.com/local-inference-lab/hyperflare-recipes/pull/345)) |

Full patch provenance and local delta diffs are indexed in [`patches/README.md`](patches/README.md).

---

## 📂 Repository Map

```text
glm-5.3-flash-dgx-spark/
├── assets/                          # Flagship dark-mode SVGs (scorecard, animated demo, charts, architecture)
├── benchmarks/                      # Reproducible OpenAI-compatible benchmark & think-off probe scripts
├── docs/
│   ├── BUILD.md                     # End-to-end build, ABI-15, node sync, export & systemd guide
│   └── BENCHMARKS.md                # Full methodology, raw v2.1 speed/quality/KL/pairwise tables
├── patches/                         # Exact local delta patches + upstream Ready-To-Merge PR index
├── profiles/                        # Drop-in llm-switch profile (glm53-abliterated-m101-vtd-dflash2-flare.conf)
├── scripts/                         # build-stack.sh, export-core.sh, and structural privacy scanner
├── systemd/                         # Sanitized production systemd units (flare-cluster & flare-rank1)
└── templates/                       # Hardened glm53-thinkoff-marked.jinja chat template
```

### Related Repositories

- **[`nepenth/spark-llm-recipes`](https://github.com/nepenth/spark-llm-recipes)** — Multi-model DGX Spark cluster recipes, historical progression logs (`m1` → `m10.1-vtd`), and standby vLLM configs.
- **[`nepenth/llm-switch`](https://github.com/nepenth/llm-switch)** — Zero-drama profile switcher for managing Hyperflare & vLLM `systemd` clusters across dual-Spark nodes (compatible with [`profiles/glm53-abliterated-m101-vtd-dflash2-flare.conf`](profiles/glm53-abliterated-m101-vtd-dflash2-flare.conf)).

---

<div align="center">
  <sub>Licensed under <a href="LICENSE">Apache 2.0</a>. Built and verified on dual NVIDIA DGX Spark / GB10 (SM121) hardware.</sub>
</div>
