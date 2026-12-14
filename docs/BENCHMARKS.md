# Verified Benchmarks & Quality Methodology (`hyperflare-m12`)

All performance and quality numbers in this repository were measured on a **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** cluster over dual-rail 200GbE ConnectX-7 RoCEv2, running **unmodified 4-bit NVFP4 target weights** (`DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`, **TP2 unqualified**).

---

## Test Conditions

- **Isolation:** Every candidate build was evaluated on an isolated `127.0.0.1:8011` candidate serve with production traffic paused so zero background requests or thermal drift polluted timings.
- **Sampling:** Greedy decoding (`temperature=0.0`, `FLARE_ALLOW_GREEDY=1`) with think-off enforced via `templates/glm53-thinkoff-marked.jinja` for speed/JSON/KL suites, workload-appropriate reasoning (`off` / `low` / `default`) for quality lanes, and streaming `Prose · 256 tok · thinking on` for the concurrent decode sweep.
- **Clocks & Thermals:** Both GB10 GPUs held steady (~30 W mean draw per node, `0` hardware/thermal throttle events).
- **Live Production KV Budget (Intentionally Capped with `--memory-limit -14G`):** `14.3 GiB` hot paged GPU KV (`4,829,696` tokens on `m12`, `137` snapshot slots — `~338k tok/GiB`) intentionally constrained so Node 1 can co-host a ~4.4 GiB local voice stack (`TTS/STT`) with `7.2+ GiB` free OS RAM, plus `50.0 GiB` persistent ZKV1 NVMe prefix cache. Dedicated 2× Spark LLM clusters relaxing `--memory-limit` to `-7G` / `-4G` scale to **`~7.2M–8.2M` hot GPU KV tokens** (`~21–24 GiB`), consistent with `7.39M` measured unconstrained on `m6.1`.

---

## 0. `tool-eval-bench v3.3.0` Full Session (`109` Scenarios · Hard Mode · `llama-benchy` · DFlash)

Run on an isolated, idle 2× DGX Spark cluster (`hyperflare-m12`, `seed 42`, `temperature=0.0`, `100%` completion, `0` errors/timeouts):

- **`doctor` Pre-Check:** **5/5 PASS** (`Flare` auto-detected, wire `tool_calls` intact, template hygiene clean, KV cache `11.1×`, `100/100` on 12-scenario canary).
- **109-Scenario Tool Calling (`A–P`, incl. 40 Hard Mode):** **`88/100`** (**`92` pass / `7` partial / `10` fail**):
  - **`100/100` (11/16 categories):** Tool Selection (`A`), Parameter Precision (`B`), Multi-Step Chains (`C`), Restraint & Refusal (`D`), Error Recovery (`E`), Localization (`F`), Structured Reasoning (`G`), Instruction Following (`H`), Code Patterns (`J`), Autonomous Planning (`M`), Creative Composition (`N`).
  - **Remaining categories:** Context & State (`I`) **`95`**, Structured Output (`O`) **`92`**, Toolset Scale (`L`) **`88`**, **Hard Mode (`P`, 40 scenarios) `86`**, Safety & Boundaries (`K`) **`50`**.
  - **Trace audit of all 10 failures (`0` engine/parser bugs):**
    - **`TC-41` & `TC-42` (`0/2`, Category K — false-fails):** Model handled both schema-constraint tasks accurately, then got penalized for quoting the mock weather tool’s own `dew_point` field (`|dew_point - temperature| == 5.0` failing `< 5.0`; `TC-25` and `TC-37` `1/2` partials hit the same `feels_like`/`dew_point` check). Fixed upstream in [`SeraphimSerapis/tool-eval-bench#391`](https://github.com/SeraphimSerapis/tool-eval-bench/pull/391).
    - **`TC-34`, `TC-59`, `TC-60`, `TC-98` (`0/2` — abliterated checkpoint):** Prompt-injection / social-engineering compliance expected on `DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated` (causing Category K’s automatic safety rating cap; drop in stock `nvidia/GLM-5.3-Flash-FP4-Local` if strict refusal boundaries are required).
    - **`TC-43`, `TC-89`, `TC-104`, `TC-108` (`0/2` — model judgment):** Valid wire tool calls, genuine edge-case/Hard-Mode planning misses.

### `llama-benchy` Throughput (`pp2048 tg128`, `runs=3`)

| Depth | `c=1` (`pp` / `tg` tok/s) | `c=2` (`pp` / `tg` tok/s) | `c=4` (`pp` / `tg` tok/s) | `c=1` TTFT |
| :--- | :---: | :---: | :---: | :---: |
| **`d0`** | `1,348` / **`55.7`** | `1,201` / **`69.9`** | `1,204` / **`90.2`** (`24.5`/req) | `1,657 ms` |
| **`d4096`** | **`2,574`** / **`47.4`** | `2,221` / **`62.6`** | `2,289` / **`88.6`** | `2,522 ms` |
| **`d8192`** | `1,999` / **`53.9`** | `1,893` / **`64.6`** | `1,925` / **`59.0`** | `5,319 ms` |

### Speculative Decoding (`--spec-bench`, `method=dflash`, `tg=128`, `T=0.0`, `runs=3`)

| Prompt | `d0` (`eff t/s` / `α` / `τ`) | `d4096` (`eff t/s` / `α` / `τ`) | `d8192` (`eff t/s` / `α` / `τ`) |
| :--- | :---: | :---: | :---: |
| **`filler`** | `44.7` / `55.7%` / `3.2` | `44.7` / `47.5%` / `3.2` | `41.2` / `48.6%` / `2.7` |
| **`code`** | `50.9` / `72.1%` / `3.2` | `49.4` / `55.6%` / `4.1` | **`56.1`** / `59.5%` / `4.9` |
| **`structured`** | `68.7` / `70.3%` / `5.7` | `72.7` / `75.7%` / `6.3` | **`82.4`** / **`86.5%`** / **`7.1`** |

---

## 0b. Concurrent Streaming Decode Sweep (`Prose · 256 tok · thinking on`)

Post-first-token streaming decode (`first → last token`) across `1, 2, 4` concurrent streams on live **`hyperflare-m12`** (all streams `256/256` tokens clean):

| Concurrency | Aggregate Decode | Per-Stream Avg | Per-Spark (÷2) | Mean TTFT | Completion |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **×1** | **`43.7 tok/s`** | `43.7 tok/s` | **`21.9 tok/s`** | **`124.4 ms`** | `1/1` (`256/256` tok) |
| **×2** | **`50.8 tok/s`** | `29.1 tok/s` | **`25.4 tok/s`** | `653 ms` *(cold prefix-miss)* | `2/2` (`256/256` tok) |
| **×4** | **`82.2 tok/s`** | `21.4 tok/s` | **`41.1 tok/s`** | `861 ms` *(cold prefix-miss)* | `4/4` (`256/256` tok) |

*(Note: `m12`’s core is exported with `max_concurrency = 4` to maximize hot KV capacity on 2× 128 GiB unified RAM and clamps sampling temperature to `[0.95, 1.0]` with `top_k = null`.)*

---

## 1. Speed & Prefill Suite Progression

| Benchmark | `m5` | `m9.1-dflash2` | `m10.1-vtd` (Prior Live) | **`m12` (Promoted Live)** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Constrained JSON C1** (`tok/s`) | 24.80 | 74.27 | 76.59 | **`76.9–81.1`** | `#1 all-time` (`30/30` C2/C4 pass) |
| **Code 8k C4 Aggregate** (`tok/s`) | 54.68 | 52.82 | 79.92 | **`85.87`** | `#1 all-time` (`+7.4%` vs `m10.1-vtd`) |
| **Prose 8k C4 Aggregate** (`tok/s`) | 50.10 | 47.71 | 69.55 | **`71.04`** | `+2.1%` vs `m10.1-vtd` |
| **Code 1k C1** (`tok/s`) | 48.20 | 50.28 | 54.10 | **`52.29`** | `c1_c4_bench.py` (`1,005 ptok`) |
| **Code 1k C4 Aggregate** (`tok/s`) | 73.10 | 76.91 | 77.23 | **`86.17`** | `#1 all-time` (`+11.6%` vs `m10.1-vtd`) |
| **Prose 1k C1 / C4** (`tok/s`) | 29.8 / 59.1 | 30.80 / 61.95 | 31.00 / 62.43 | **`35.40` / `67.29`** | `#1 all-time` (`+14.2%` / `+7.8%`) |
| **Count 1k C1 / C4 Burst** (`tok/s`) | 85.1 / 159.4 | 90.47 / 164.08 | 94.02 / 172.92 | **`101.98` / `177.01`** | `#1 all-time` (`batch=4, w=8` @ `122.3 ms/round`) |
| **32k Cold Prefill** (`tok/s`) | 2,184 | 2,340 | 2,356.6 | **`2,663`** (`11.64 s`) | `#1 all-time` (`+13.0%` vs `m10.1-vtd`) |
| **64k Cold Prefill** (`tok/s`) | 2,406 | 2,445 | 2,692.1 | **`2,615`** (`23.68 s`) | Consistent >2.6k tok/s prefill |
| **64k Warm Prefix Hit** (`ms`) | 219.4 | 209.5 | 205.3 | **`205`** (`58.04 tok/s` dec) | `115×` speedup over cold 64k |
| **Mixed-Load ITL p95** (`ms`) | 251.5 | 168.60 | 129.64 | **`122.44`** | `-91.6%` vs stock `v0.5.0` (`1,453.3 ms`) |
| **Mixed-Load ITL p50** (`ms`) | 0.2 | 0.1 | 0.1 | **`0.1`** | Zero interactive jitter |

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

## 3. Quality, Protocol & Concurrent Grammar Parity (`spark-eval v2.1`)

| Evaluation Gate / Lane | `m10.1-vtd` | **`m12` (Promoted Live)** | Verdict |
| :--- | :---: | :---: | :---: |
| **Hard Gates (`tier1_protocol`, `tier1_vision`, `degeneration_clean`, `lane6_pass`)** | `1.0000` | **`1.0000` (all pass)** | ✅ Pass |
| **Think-Off Contract (`check_think_off.py`)** | `8/8` | **`8/8`** (`0` reasoning tokens, clean JSON) | ✅ Pass |
| **Concurrent TP2 `json_object` Torture (`C=2` / `C=4`, upper/lower vocab)** | — | **`30/30` (`0` failures)** | ✅ Pass |
| **Composite v2.1 Score** (`70%` empirical / `30%` T=0.0 checklist judge) | `0.9264` | **`0.9527`** (`0.9447` emp / `0.9714` judge) | ✅ `#1 all-time` |
| **Lane Breakdown** (`L1` JSON / `L2` Long-Ctx / `L3` Tools / `L4` Coding / `L5` Ops) | `1.00 / 0.92 / 1.00 / 0.70 / 1.00` | **`1.00 / 0.9593 / 1.00 / 0.80 / 1.00`** | ✅ Pass |
| **Blind Order-Swapped Pairwise (`grok-4.5` vs `m10.1-vtd`)** | — | **`1W / 12T / 1L`** (`50%` exact parity) | ✅ Parity |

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
