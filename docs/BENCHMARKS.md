# Verified Benchmarks & Quality Methodology (`hyperflare-m10.1-vtd`)

All performance and quality numbers in this repository were measured on a **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** cluster over dual-rail 200GbE ConnectX-7 RoCEv2, running **unmodified NVFP4 target weights** (`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`, **TP2 unqualified**).

---

## Test Conditions

- **Isolation:** Every candidate build was evaluated on an isolated `127.0.0.1:8011` candidate serve with production traffic paused so zero background requests or thermal drift polluted timings.
- **Sampling:** Greedy decoding (`temperature=0.0`, `FLARE_ALLOW_GREEDY=1`) with think-off enforced via `templates/glm53-thinkoff-marked.jinja` for speed/JSON/KL suites, and workload-appropriate reasoning (`off` / `low` / `default`) for quality lanes.
- **Clocks & Thermals:** Both GB10 GPUs held steady at `2,093 MHz` (~30 W mean draw per node, `0` hardware/thermal throttle events).
- **Live Production KV Budget (Intentionally Capped with `--memory-limit -14G`):** `14.3 GiB` hot paged GPU KV (`4,837,376` tokens, `137` snapshot slots — `~338k tok/GiB`) intentionally constrained so Node 1 can co-host a ~4.4 GiB local voice stack (`TTS/STT`) with `7.2+ GiB` free OS RAM, plus `50.0 GiB` persistent ZKV1 NVMe prefix cache (`239/239` records cleanly restored across restarts). Dedicated 2× Spark LLM clusters relaxing `--memory-limit` to `-7G` / `-4G` scale to **`~7.2M–8.2M` hot GPU KV tokens** (`~21–24 GiB`), consistent with `7.39M` measured unconstrained on `m6.1`.

---

## 1. Speed & Prefill Suite Progression

| Benchmark | `m5` | `m7rt-m6core` | `m9.1-dflash2` | `m10.0` (No VTD) | **`m10.1-vtd` (Live)** | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 53.30 | 74.27 | 26.37 | **`76.59`** | `#1 all-time` (`+190.4%` vs non-VTD) |
| **Code 8k C4 Aggregate** (`tok/s`) | 54.68 | 52.96 | 52.82 | 77.34 | **`79.92`** | `#1 all-time` (`+51.3%` vs `m9.1`) |
| **Prose 8k C4 Aggregate** (`tok/s`) | 50.10 | 49.40 | 47.71 | 74.68 | **`69.55`** | `+45.8%` vs `m9.1` |
| **Code 1k C1** (`tok/s`) | 48.20 | 49.00 | 50.28 | 52.94 | **`54.10`** | `#1 all-time` (`+7.6%` vs `m9.1`) |
| **Code 1k C4 Aggregate** (`tok/s`) | 73.10 | 74.80 | 76.91 | 77.66 | **`77.23`** | `+0.4%` vs `m9.1` |
| **Prose 1k C1 / C4** (`tok/s`) | 29.8 / 59.1 | 30.2 / 60.4 | 30.80 / 61.95 | 31.12 / 63.01 | **`31.00` / `62.43`** | Flat within noise |
| **Count 1k C1 / C4** (`tok/s`) | 85.1 / 159.4 | 88.2 / 161.0 | 90.47 / 164.08 | 93.49 / 172.09 | **`94.02` / `172.92`** | `#1 all-time` (`+3.9%` / `+5.4%`) |
| **TTFT 1k C1** (`ms`) | 561.0 | 534.0 | 512.0 | 503.1 | **`500.4`** | `#1 all-time` |
| **32k Cold Prefill** (`tok/s`, `32,138 tok`) | 2,184 | 2,291 | 2,340 | 2,640.3 | **`2,356.6`** (`13.64 s`) | `#299` 8k 2-uBatch prefill |
| **64k Cold Prefill** (`tok/s`, `64,156 tok`) | 2,406 | 2,465.9 | 2,445 | 2,522.2 | **`2,692.1`** (`23.83 s`) | `#1 all-time` (`+226 tok/s` vs `m7rt`) |
| **64k Warm Prefix Hit** (`ms`) | 219.4 | 208.1 | 209.5 | 207.8 | **`205.3`** | `116×` speedup over cold 64k |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 196.5 | 168.60 | 138.2 | **`129.64`** | `-91%` vs stock `v0.5.0` (`1,453.3 ms`) |
| **Mixed-Load ITL p50** (`ms`) | 0.2 | 0.2 | 0.1 | 0.1 | **`0.1`** | Zero interactive jitter |
| **Speed Suite Total Wall** (`s`) | — | — | 208.58 | 212.14 | **`195.86`** | `#1 all-time` (`-6.1%`) |

---

## 2. Production Concurrency Collision Stress Test (Lane 6, C=4)

Simulates four real services colliding simultaneously on `:8000` under `--scheduler-policy throughput`:
- `1×` long-context 64k compaction (`reasoning_effort: low`, `max_tokens: 4096`)
- `2×` rapid think-off structured-JSON extraction streams (`3k–12k` context)
- `1×` interactive digest stream

| Metric | `m9.1-dflash2` | **`m10.1-vtd`** | Gate Threshold |
| :--- | :---: | :---: | :---: |
| **Pass Rate / Errors / Timeouts** | `100%` (`0` err) | **`100%` (`0` err)** | `0` timeouts / `0` errors |
| **64k Long Compaction Wall** | `101.66 s` | **`92.97 s`** (`-8.5%`) | `< 180 s` |
| **Digest Stream TTFT** | `23.90 s` | **`22.75 s`** (`-4.8%`) | `< 120 s` (no HoL starvation) |
| **Structured JSON Max Wall** | `28.10 s` | **`27.45 s`** | `< 60 s` |

---

## 3. Quality, Protocol & Lossless KL Parity (`spark-eval v2.1`)

| Evaluation Gate / Lane | `m10.1-vtd` Result | Verdict |
| :--- | :---: | :---: |
| **Hard Gates (`tier1_protocol`, `tier1_vision`, `degeneration_clean`, `lane6_pass`)** | **`1.0000` (all pass)** | ✅ Pass |
| **Think-Off Contract (`check_think_off.py`)** | **`8/8`** (`0` reasoning tokens, clean JSON) | ✅ Pass |
| **Composite v2.1 Score** (`70%` empirical / `30%` T=0.0 checklist judge) | **`0.9264`** (`0.9132` emp / `0.9571` judge) | ✅ Pass |
| **Lane Breakdown** (`L1` JSON / `L2` Long-Ctx / `L3` Multi-Turn Tools / `L4` Bounded Coding / `L5` Ops Triage) | `L1=1.00`, `L2=0.92`, `L3=1.00`, `L4=0.70`, `L5=1.00` | ✅ Pass |
| **KL Canary (`top_logprobs=5`, `T=0.0`, 25 prompts)** | **`25/25 = 100.0%` exact top-1 agreement** (`mean_jsd = 0.0070`) | ✅ Lossless |
| **Blind Order-Swapped Pairwise (`grok-4.5` vs `m9.1-dflash2`)** | **`0W / 13T / 1L`** (`13/14` ties) | ✅ Parity |
| **Full Eval Wall Time** (all 6 lanes + speed suite) | **`856.21 s`** (`-5.7%` vs `m9.1` `908 s`) | ✅ `#1 all-time` |

---

## 4. Reproducing Benchmarks Locally

All benchmark scripts in [`benchmarks/`](../benchmarks/) talk standard OpenAI-compatible HTTP (`urllib` / `httpx` / `asyncio`) and have zero private infrastructure dependencies:

```bash
# 1. Think-off protocol compliance (8/8 zero-reasoning-leak verification)
python3 benchmarks/check_think_off.py --base-url http://127.0.0.1:8000/v1 --model spark-llm

# 2. 3D VTD constrained JSON throughput
python3 benchmarks/bench_constrained_json.py --base-url http://127.0.0.1:8000 --model spark-llm

# 3. C1/C4 decode & 8k context throughput
python3 benchmarks/c1_c4_bench.py http://127.0.0.1:8000/v1/chat/completions spark-llm

# 4. Mixed-load ITL p95 (2x streaming decodes overlapped with 2x 34k cold prefills)
python3 benchmarks/mixed_itl_bench.py --url http://127.0.0.1:8000/v1 --model spark-llm --prefill-words 15000

# 5. Client cancellation + 128k long-context stability probe
python3 benchmarks/cancel_and_n128k_bench.py --base-url http://127.0.0.1:8000 --model spark-llm
```
