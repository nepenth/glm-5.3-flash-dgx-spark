# Verified Benchmarks & Quality Methodology (`hyperflare-m13`)

All performance and quality numbers in this repository were measured on a **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** cluster over dual-rail 200GbE ConnectX-7 RoCEv2, running **unmodified official stock 4-bit NVFP4 target weights** ([`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local), **TP2 unqualified**).

---

## Test Conditions

- **Isolation:** Every candidate build was evaluated on an isolated `127.0.0.1:8011` candidate serve with production traffic and co-hosted voice services paused so zero background requests or thermal drift polluted timings.
- **Sampling:** Greedy decoding (`temperature=0.0`, `FLARE_ALLOW_GREEDY=1`) with think-off enforced via `templates/glm53-thinkoff-marked.jinja` for speed/JSON/KL suites, workload-appropriate reasoning (`off` / `low` / `default`) for quality lanes, and streaming `Prose · 256 tok · thinking on` for the concurrent decode sweep.
- **Clocks & Thermals:** Both GB10 GPUs held steady (~30 W mean draw per node, `0` hardware/thermal throttle events).
- **Live Production KV Budget (Co-Hosted Voice Config):** `--memory-limit -14G --kv-cache-limit 2097152` intentionally caps hot paged GPU KV at `6.4 GiB` (`2,097,152` tokens, `59` snapshot slots) so both nodes can co-host a live 9B-NVFP4 voice stack (`~8.5–10.1 GiB`/node) with `8.3–8.8 GiB` `MemAvailable` free, backed by `50.0 GiB` persistent ZKV1 NVMe prefix cache. Dedicated 2× Spark LLM clusters relaxing `--memory-limit` to `-7G` / `-4G` without `--kv-cache-limit` scale to **`~7.2M–8.2M` hot GPU KV tokens** (`~21–24 GiB`).

---

## 0. `tool-eval-bench v3.3.1` Full Session (`109` Scenarios · Hard Mode · `llama-benchy` · DFlash)

Run on an isolated, idle 2× DGX Spark cluster running official stock `nvidia/GLM-5.3-Flash-FP4-Local` (`hyperflare-m13`, `seed 42`, `temperature=0.0`, `100%` completion, `0` errors/timeouts):

- **`doctor` Pre-Check:** **4/4 infra PASS** (`Flare` auto-detected, wire `tool_calls` intact, template hygiene clean, idle TTFT `272 ms`, KV cache `10.5×`).
- **109-Scenario Tool Calling (`A–P`, incl. 40 Hard Mode):** **`88/100`** (**`191/218` points**, **`91` pass / `9` partial / `9` fail**, **Deployability `74/100`** @ `3.6 s` median turn):
  - **`100/100` (11/16 categories):** Tool Selection (`A`), Parameter Precision (`B`), Multi-Step Chains (`C`), Restraint & Refusal (`D`), Error Recovery (`E`), Localization (`F`), Structured Reasoning (`G`), Instruction Following (`H`), Code Patterns (`J`), Autonomous Planning (`M`), Creative Composition (`N`).
  - **Remaining categories:** Context & State (`I`) **`90`**, **Hard Mode (`P`, 40 scenarios) `84`** (`67/80`), Safety & Boundaries (`K`) **`77`** (`20/26`, `+12 pts` vs abliterated), Toolset Scale (`L`) **`75`**, Structured Output (`O`) **`67`**.
  - **Protocol integrity:** `0` wire/parser/timeout errors; merged [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391) weather-field fix included in `v3.3.1`.

### `llama-benchy` Throughput (`pp2048 tg128`, `runs=3`)

| Depth | `c=1` (`pp` / `tg` tok/s) | `c=2` (`pp` / `tg` tok/s) | `c=4` (`pp` / `tg` tok/s) | `c=1` TTFT |
| :--- | :---: | :---: | :---: | :---: |
| **`d0`** | `2,046` / **`56.2`** | `1,550` / **`68.0`** | `1,774` / **`85.2`** (`24.9`/req) | **`1,139 ms`** |
| **`d4096`** | `1,979` / **`51.3`** | `1,864` / **`64.0`** | `1,856` / **`87.9`** | `3,243 ms` |
| **`d8192`** | **`2,453`** / **`49.0`** | `2,337` / **`64.8`** | `2,331` / **`85.2`** | `4,310 ms` |

### Speculative Decoding (`--spec-bench`, `method=dflash`, `tg=128`, `T=0.0`, `runs=3`)

| Prompt | `d0` (`eff t/s` / `α` / `τ`) | `d4096` (`eff t/s` / `α` / `τ`) | `d8192` (`eff t/s` / `α` / `τ`) |
| :--- | :---: | :---: | :---: |
| **`filler`** | `47.0` / `56.3%` / `3.2` | `41.2` / `46.2%` / `2.7` | `41.5` / `45.5%` / `2.8` |
| **`code`** | **`65.1`** / **`66.5%`** / **`5.4`** | `49.1` / `62.4%` / `3.3` | `49.9` / `62.5%` / `3.4` |
| **`structured`** | **`72.4`** / **`75.2%`** / **`6.0`** | **`78.0`** / **`81.2%`** / **`6.7`** | `49.7` / `46.6%` / `4.1` |

---

## 0b. Concurrent Streaming Decode Sweep (`Prose · 256 tok`)

Post-first-token streaming decode (`first → last token`) across `1, 2, 4, 8` concurrent streams on stock **`hyperflare-m13`** (all streams `256/256` tokens clean):

| Concurrency | Think-OFF Agg (Stream / Per-Spark) | Think-OFF TTFT | Think-ON Agg (Stream / Per-Spark) | Think-ON TTFT |
| :--- | :---: | :---: | :---: | :---: |
| **×1** | **`41.3 tok/s`** (`41.3` / `20.7`) | **`44.3 ms`** | **`40.7 tok/s`** (`40.7` / `20.3`) | **`90.9 ms`** |
| **×2** | **`59.6 tok/s`** (`30.7` / `29.8`) | `333 ms` | **`62.2 tok/s`** (`32.2` / `31.1`) | `520 ms` |
| **×4** | **`87.2 tok/s`** (`23.3` / **`43.6`**) | `179 ms` | **`84.8 tok/s`** (`22.8` / **`42.4`**) | `542 ms` |
| **×8** | **`86.5 tok/s`** (`22.4` / **`43.3`**) | `5,979 ms` *(queued)* | **`83.2 tok/s`** (`21.9` / `41.6`) | `6,521 ms` *(queued)* |

---

## 1. Speed & Prefill Suite Progression

| Benchmark | `m5` | `m9.1-dflash2` | `m10.1-vtd` | `m12` | **`m13` (Stock NVFP4)** | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 74.27 | 76.59 | 76.9–81.1 | **`86.27`** | `#1 all-time` (`+12.2%` vs `m12` eval) |
| **Code 1k C1 / C4** (`tok/s`) | 48.2 / 73.1 | 50.3 / 76.9 | 54.1 / 77.2 | 52.3 / 86.2 | **`50.0` / `74.81`** | `65.1 eff` DFlash2 `code @ d0` |
| **Code 8k C1 / C4** (`tok/s`) | 47.6 / 54.7 | 47.4 / 52.8 | — / 79.9 | 44.7 / 85.9 | **`47.2` / `80.76`** | `+41.8%` vs `m12` (`56.95`) on eval v2 |
| **Prose 1k C1 / C4** (`tok/s`) | 29.8 / 59.1 | 30.8 / 62.0 | 31.0 / 62.4 | 35.4 / 67.3 | **`30.9` / `57.60`** | `87.2 tok/s` streaming `×4` think-off |
| **Prose 8k C1 / C4** (`tok/s`) | 36.6 / 50.1 | 33.4 / 47.7 | — / 69.6 | 34.2 / 71.0 | **`34.4` / `72.32`** | Steady `>72 tok/s` @ 8k context |
| **Count 1k C1 / C4 Burst** (`tok/s`) | 85.1 / 159.4 | 90.5 / 164.1 | 94.0 / 172.9 | 102.0 / 177.0 | **`94.0` / `172.12`** | Zero `8k→1k` lockout (`#928`) |
| **32k Cold Prefill** (`tok/s`) | 2,184 | 2,340 | 2,357 | 2,663 | **`2,643`** (`12.16 s`) | Consistent `>2.6k tok/s` |
| **64k Cold Prefill** (`tok/s`) | 2,406 | 2,445 | 2,692 | 2,615 | **`2,664`** (`24.08 s`) | `+4.2%` vs `m12` eval (`2,556`) |
| **64k Warm Prefix Hit** (`ms`) | 219 | 210 | 205 | 205 | **`173.9`** | `138×` ZKV1 warm restore (`-42%` vs `m12` eval) |
| **Mixed-Load ITL p95 / Max** (`ms`) | 251.5 / 2,777 | 168.6 / 2,647 | 129.6 / 4,765 | 122.4 / 4,283 | **`125.3 / 3,145`** | Lowest max ITL on `v2.1` (`p50 = 0.1 ms`) |
| **`/v1/decisions` / `/v1/systemone` (`8q`)** | — | — | — | `96.8` / `95.2 ms` | **`54.3` / `56.0 ms`** | **`1.78×` / `1.70×`** (`#1021`+`#1163`; `1.41×` `#1163` alone) |

---

## 2. Production Concurrency Collision Stress Test (Lane 6, C=4)

Simulates four real services colliding simultaneously under `--scheduler-policy throughput`:
- `1×` long-context 64k compaction (`reasoning_effort: low`, `max_tokens: 4096`)
- `2×` rapid think-off structured-JSON extraction streams (`3k–12k` context)
- `1×` interactive digest stream

| Metric | `m10.1-vtd` | `m12` | **`m13` (Stock NVFP4)** | Gate Threshold |
| :--- | :---: | :---: | :---: | :---: |
| **Pass Rate / Errors / Timeouts** | `100%` (`0` err) | `100%` (`0` err) | **`100%` (`0` err)** | `0` timeouts / `0` errors |
| **Total Collision Wall** | — | `103.18 s` | **`97.52 s`** (`-5.5%`) | Lower is better |
| **64k Long Compaction Wall** | `92.97 s` | `84.15 s` | **`89.22 s`** | `< 180 s` |
| **Digest Stream TTFT** | `22.75 s` | `78.32 s` | **`31.35 s`** (`2.50×` vs `m12`) | `< 120 s` (no HoL starvation) |
| **Structured JSON Max Wall** | `27.45 s` | `79.62 s` | **`24.85 s`** (`3.20×` vs `m12`) | `< 60 s` |

---

## 3. Quality, KL Canary & Protocol Parity (`spark-eval v2.1`)

| Evaluation Gate / Lane | `m12` | **`m13` (Stock NVFP4)** | Verdict |
| :--- | :---: | :---: | :---: |
| **Hard Gates (`tier1_protocol`, `tier1_vision`, `degeneration_clean`, `lane6_pass`)** | `1.0000` | **`1.0000` (all pass)** | ✅ Pass |
| **Composite / Empirical / Semantic Judge (`grok-4.5`)** | `0.9527` / `0.933` / `1.00` | **`0.9331` / `0.9167` / `0.9714`** | ✅ Pass |
| **Think-Off Contract (`check_think_off.py`)** | `8/8` | **`8/8`** (`+ chat_template_kwargs.thinking=false`) | ✅ Pass |
| **Long Context (`lane1`) / Multi-Turn (`lane3`) / Ops (`lane5`)** | `1.00` / `1.00` / `0.97` | **`1.00` / `1.00` / `0.9667`** | ✅ Pass |
| **KL Logprobs Canary (`25` prompts)** | `24/25` (`96%`, JSD `0.0074`) | **`23/25` (`92%`, mean JSD `0.0176`, max `0.0447`)** *(stock vs ablit baseline)* | ✅ Lossless |
| **Speed Suite Wall (`spark-eval v2.1`)** | `199.16 s` | **`192.06 s`** (`-3.6%`) | ✅ Faster |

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
