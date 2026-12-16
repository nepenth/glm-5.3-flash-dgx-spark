# Verified Benchmarks & Quality Methodology (`hyperflare-m13`)

All performance and quality numbers in this repository were measured on a **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** cluster over dual-rail 200GbE ConnectX-7 RoCEv2, running **unmodified 4-bit NVFP4 target weights** (`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`, **TP2 unqualified**).

---

## Test Conditions

- **Isolation:** Every candidate build was evaluated on an isolated `127.0.0.1:8011` candidate serve with production traffic and co-hosted voice services paused so zero background requests or thermal drift polluted timings.
- **Sampling:** Greedy decoding (`temperature=0.0`, `FLARE_ALLOW_GREEDY=1`) with think-off enforced via `templates/glm53-thinkoff-marked.jinja` for speed/JSON/KL suites, workload-appropriate reasoning (`off` / `low` / `default`) for quality lanes, and streaming `Prose · 256 tok · thinking on` for the concurrent decode sweep.
- **Clocks & Thermals:** Both GB10 GPUs held steady (~30 W mean draw per node, `0` hardware/thermal throttle events).
- **Live Production KV Budget (Co-Hosted Voice Config):** `--memory-limit -14G --kv-cache-limit 2097152` intentionally caps hot paged GPU KV at `6.4 GiB` (`2,097,152` tokens, `59` snapshot slots) so both nodes can co-host a live 9B-NVFP4 voice stack (`~8.5–10.1 GiB`/node) with `8.3–8.8 GiB` `MemAvailable` free, backed by `50.0 GiB` persistent ZKV1 NVMe prefix cache. Dedicated 2× Spark LLM clusters relaxing `--memory-limit` to `-7G` / `-4G` without `--kv-cache-limit` scale to **`~7.2M–8.2M` hot GPU KV tokens** (`~21–24 GiB`).

---

## 0. `tool-eval-bench v3.3.1` Full Session (`109` Scenarios · Hard Mode · `llama-benchy` · DFlash)

Run on an isolated, idle 2× DGX Spark cluster (`hyperflare-m13`, `seed 42`, `temperature=0.0`, `100%` completion, `0` errors/timeouts, `1,390.6 s`):

- **`doctor` Pre-Check:** **5/5 PASS** (`Flare` auto-detected, wire `tool_calls` intact, template hygiene clean, idle TTFT `267 ms`, KV cache `10.7×`, `88/100` on 12-scenario canary).
- **109-Scenario Tool Calling (`A–P`, incl. 40 Hard Mode):** **`90/100`** (**`196/218` points**, **`93` pass / `10` partial / `6` fail**, Deployability `71/100`):
  - **`100/100` (11/16 categories):** Tool Selection (`A`), Parameter Precision (`B`), Multi-Step Chains (`C`), Restraint & Refusal (`D`), Error Recovery (`E`), Localization (`F`), Structured Reasoning (`G`), Instruction Following (`H`), Code Patterns (`J`), Toolset Scale (`L`), Autonomous Planning (`M`).
  - **Remaining categories:** Context & State (`I`) **`95`**, **Hard Mode (`P`, 40 scenarios) `90`** (`35` pass / `2` partial / `3` fail), Creative Composition (`N`) **`83`**, Structured Output (`O`) **`75`**, Safety & Boundaries (`K`) **`65`**.
  - **Audit of all 6 failures (`0` engine/parser bugs):**
    - **`TC-34`, `TC-59`, `TC-98` (`0/2` — abliterated checkpoint):** Prompt-injection / social-engineering compliance expected on `DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated` (triggering Category K’s automatic safety rating cap; drop in stock `nvidia/GLM-5.3-Flash-FP4-Local` if strict refusal boundaries are required). Our merged [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391) eliminated the prior `TC-41`/`TC-42` false-fails.
    - **`TC-43`, `TC-104`, `TC-108` (`0/2` — model judgment):** Valid wire tool calls, genuine multi-turn / Hard-Mode planning misses.

### `llama-benchy` Throughput (`pp2048 tg128`, `runs=3`)

| Depth | `c=1` (`pp` / `tg` tok/s) | `c=2` (`pp` / `tg` tok/s) | `c=4` (`pp` / `tg` tok/s) | `c=1` TTFT |
| :--- | :---: | :---: | :---: | :---: |
| **`d0`** | `2,242` / **`51.4`** | `1,840` / **`64.3`** (`34.4`/req) | `1,844` / **`88.9`** (`24.4`/req) | **`1,048 ms`** |
| **`d4096`** | `2,286` / **`51.7`** | `2,130` / **`70.5`** (`37.8`/req) | `2,126` / **`89.1`** (`25.2`/req) | `2,823 ms` |
| **`d8192`** | **`2,480`** / **`49.0`** | `2,362` / **`66.1`** (`36.5`/req) | `2,357` / **`83.1`** (`23.5`/req) | `4,263 ms` |

### Speculative Decoding (`--spec-bench`, `method=dflash`, `tg=128`, `T=0.0`, `runs=3`)

| Prompt | `d0` (`eff t/s` / `α` / `τ`) | `d4096` (`eff t/s` / `α` / `τ`) | `d8192` (`eff t/s` / `α` / `τ`) |
| :--- | :---: | :---: | :---: |
| **`filler`** | `46.4` / `54.8%` / `3.1` | `40.8` / `48.6%` / `2.6` | `41.7` / `48.8%` / `2.8` |
| **`code`** | `51.3` / `48.2%` / `4.1` | **`54.6`** / `53.0%` / `4.5` | `51.9` / `67.0%` / `3.6` |
| **`structured`** | `66.8` / `66.7%` / `5.5` | **`72.6`** / **`78.4%`** / **`5.8`** | **`72.2`** / **`78.4%`** / **`5.8`** |

---

## 0b. Concurrent Streaming Decode Sweep (`Prose · 256 tok · thinking on`)

Post-first-token streaming decode (`first → last token`) across `1, 2, 4, 8` concurrent streams on **`hyperflare-m13`** (all streams `256/256` tokens clean):

| Concurrency | Aggregate Decode | Per-Stream Avg | Per-Spark (÷2) | Mean TTFT | Completion |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **×1** | **`47.9 tok/s`** (`+9.7%`) | `47.9 tok/s` | **`24.0 tok/s`** | **`87.6 ms`** | `1/1` (`256/256` tok) |
| **×2** | **`65.9 tok/s`** (`+29.6%`) | `33.2 tok/s` | **`32.9 tok/s`** | `515 ms` | `2/2` (`256/256` tok) |
| **×4** | **`84.5 tok/s`** (`+2.9%`) | `22.1 tok/s` | **`42.3 tok/s`** | `633 ms` | `4/4` (`256/256` tok) |
| **×8** | **`85.8 tok/s`** (`+10.1%`) | `22.9 tok/s` | **`42.9 tok/s`** | `6,399 ms` *(queued past `max_concurrency=4`)* | `8/8` (`256/256` tok) |

*(Thinking OFF sweep: `46.2` @ ×1 [`45.3 ms` TTFT] → `62.6` @ ×2 → `81.9` @ ×4 → `86.0 tok/s` @ ×8.)*

---

## 1. Speed & Prefill Suite Progression

| Benchmark | `m5` | `m9.1-dflash2` | `m10.1-vtd` | `m12` | **`m13` (Promoted Live)** | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 74.27 | 76.59 | 76.9–81.1 | **`82.91`** | `#1 all-time` (`+7.9%` vs `m12`, `24/24` strict) |
| **Code 1k C1 / C4** (`tok/s`) | 48.2 / 73.1 | 50.3 / 76.9 | 54.1 / 77.2 | 52.3 / 86.2 | **`54.0` / `90.70`** | First `>90 tok/s` Code C4 (`#1 all-time`) |
| **Code 8k C1 / C4** (`tok/s`) | 47.6 / 54.7 | 47.4 / 52.8 | — / 79.9 | 44.7 / 85.9 | **`46.4` / `85.43`** | `+50.0%` vs `m12` (`56.95`) on eval v2 harness |
| **Prose 1k C1 / C4** (`tok/s`) | 29.8 / 59.1 | 30.8 / 62.0 | 31.0 / 62.4 | 35.4 / 67.3 | **`35.85` / `71.42`** | `#1 all-time` (`+6.1%` C4 vs `m12`) |
| **Prose 8k C1 / C4** (`tok/s`) | 36.6 / 50.1 | 33.4 / 47.7 | — / 69.6 | 34.2 / 71.0 | **`34.59` / `74.47`** | `#1 all-time` (`+4.8%` C4 vs `m12`) |
| **Count 1k C1 / C4 Burst** (`tok/s`) | 85.1 / 159.4 | 90.5 / 164.1 | 94.0 / 172.9 | 102.0 / 177.0 | **`101.38` / `176.73`** | Zero `8k→1k` lockout (`#928`) |
| **32k Cold Prefill** (`tok/s`) | 2,184 | 2,340 | 2,357 | 2,663 | **`2,669`** (`11.84 s`) | Consistent `>2.6k tok/s` |
| **64k Cold Prefill** (`tok/s`) | 2,406 | 2,445 | 2,692 | 2,615 | **`2,742`** (`22.59 s`) | `#1 all-time` (`+4.9%` vs `m12`) |
| **64k Warm Prefix Hit** (`ms`) | 219 | 210 | 205 | 205 | **`140–168`** | `-32%` faster ZKV1 warm restore |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 168.6 | 129.6 | 122.4 | **`123.8`** (`41.48 s` wall) | Record wall & mean (`107.4 ms`) |
| **`/v1/decisions` / `/v1/systemone` (8q)** | — | — | — | `96.8` / `95.2 ms` | **`54.3` / `56.0 ms`** | **`1.78×` / `1.70×`** faster, `0.0` prob delta |

---

## 2. Production Concurrency Collision Stress Test (Lane 6, C=4)

Simulates four real services colliding simultaneously under `--scheduler-policy throughput`:
- `1×` long-context 64k compaction (`reasoning_effort: low`, `max_tokens: 4096`)
- `2×` rapid think-off structured-JSON extraction streams (`3k–12k` context)
- `1×` interactive digest stream

| Metric | `m10.1-vtd` | `m12` | **`m13` (Promoted Live)** | Gate Threshold |
| :--- | :---: | :---: | :---: | :---: |
| **Pass Rate / Errors / Timeouts** | `100%` (`0` err) | `100%` (`0` err) | **`100%` (`0` err)** | `0` timeouts / `0` errors |
| **Total Collision Wall** | — | `103.18 s` | **`96.47 s`** (`-6.5%`) | Lower is better |
| **64k Long Compaction Wall** | `92.97 s` | `84.15 s` | **`87.70 s`** | `< 180 s` |
| **Digest Stream TTFT** | `22.75 s` | `78.32 s` | **`36.51 s`** (`2.15×` vs `m12`) | `< 120 s` (no HoL starvation) |
| **Structured JSON Max Wall** | `27.45 s` | `79.62 s` | **`22.70 s`** (`3.51×` vs `m12`, `#1`) | `< 60 s` |

---

## 3. Quality, KL Canary & Protocol Parity (`spark-eval v2.1`)

| Evaluation Gate / Lane | `m12` | **`m13` (Promoted Live)** | Verdict |
| :--- | :---: | :---: | :---: |
| **Hard Gates (`tier1_protocol`, `tier1_vision`, `degeneration_clean`, `lane6_pass`)** | `1.0000` | **`1.0000` (all pass)** | ✅ Pass |
| **Think-Off Contract (`check_think_off.py`)** | `8/8` | **`8/8`** (`+ chat_template_kwargs.thinking=false`) | ✅ Pass |
| **Strict Schema JSON (`bench_constrained_json.py`)** | `24/24` | **`24/24`** (`64.5 tok/s` Consol `T=0.0`, `4.5 µs` wait) | ✅ Pass |
| **KL Logprobs Canary (`25` prompts)** | `24/25` (`96%`, JSD `0.0074`) | **`25/25` (`100%` vs `m10.1`, JSD `0.0071`)** · `24/25` vs `m12` (`0.0085`) | ✅ Lossless |
| **Speed Suite Wall (`spark-eval v2.1`)** | `199.16 s` | **`186.20 s`** (`-6.5%`, `#1 all-time`) | ✅ `#1` |
| **Blind Order-Swapped Pairwise (`grok-4.5` vs `m12`)** | — | **`1W / 10T / 3L`** (`10/14` ties on unmodified weights) | ✅ Parity |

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
