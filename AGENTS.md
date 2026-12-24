# AGENTS.md — Coding Agent Guide for `glm-5.3-flash-dgx-spark`

This repository documents and packages our production **`hyperflare-m13`** serving recipe for **GLM-5.3-Flash (100% unmodified 4-bit NVFP4)** on **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** clusters connected over dual-rail 200GbE ConnectX-7 RoCEv2.

## Quick Orientation

- **Primary Model:** Official stock `nvidia/GLM-5.3-Flash-FP4-Local` (100% unmodified 4-bit NVFP4; drop-in compatible with any GLM-5.3-Flash NVFP4 fine-tune).
- **Active Release:** **`hyperflare-m13`** (supersedes `m12`, `m10.1-vtd`, `m9.1-dflash2`, `m7rt`, and `m5`).
- **Target Platform Note:** 2× GB10 GLM-5.3 over dual-rail RoCEv2 TP2 is a community-validated setup (upstream targets TP4). Only add upstream's `unqualified` tag inside upstream Hyperflare PRs if reviewers expect it.
- **Zero External Comparisons:** Keep this repo standalone. Do not add comparative tables, claims, or references to other users’ recipes, engines, or quantization labs.

## Core Architecture (`hyperflare-m13`)

1. **Unmodified 4-bit NVFP4 Target Weights + MXFP8 DFlash2 (`w=8`) + NVFP4 Draft Head:** Never quantize target weights below NVFP4.
2. **RoCE One-Shot CuTe Sync (`#1146`) + Prefill Microbatch Pipelining (`#299`):** Delivers `2,664 tok/s` 64k cold prefill, `87.9 tok/s` `llama-benchy` 4K C4, and `3.2×` faster Lane 6 JSON collision.
3. **Option-A In-Graph TP2 Grammar Broadcast (`#1008` + `recipes#345`) + `#928` Multi-Stratum Cost:** Rank-0-authoritative `PreparedBroadcast` inside `PreparedVocabularySoftmax` (`86.3 tok/s` `json_object`, `78.0 eff tok/s` DFlash2 @ `4K`, `α = 81.2%`) plus multi-stratum cost modeling with zero `8k→1k` draft-width lockout.
4. **Batched `/v1/decisions` & `/v1/systemone` (`#1021` + `#1163`):** Wave-0 prefix seeding + `max_active` waves (`#1021`) + pass-1 skip & shared-prefix tokenization (`#1163`, `1.41×` standalone) (`54.3 ms` `/v1/decisions`, `56.0 ms` `/v1/systemone`).
5. **Runtime Storage & KV Invariants:**
   - **Zero NFS at runtime:** Exported core + `50G` ZKV1 persistent NVMe prefix cache live on local NVMe on both nodes (`TimeoutStopSec=105` paired with `--prefix-cache-drain-on-shutdown=90s`).
   - **Memory Budget:** `--memory-limit -14G --kv-cache-limit 2097152` intentionally caps hot GPU KV at `6.4 GiB` (`2.10M` tokens, `59` slots) for co-hosted live voice (`8.3–8.8 GiB` `MemAvailable`/node); dedicated LLM clusters (`-7G` to `-4G`, no `--kv-cache-limit`) scale to `~7.2M–8.2M` hot GPU KV tokens (`~338k tok/GiB`).
   - **Startup Ordering (Co-Hosted):** Start `flare-rank1` + `flare-cluster` *before* co-hosted GPU services so Flare claims its KV pool first.
   - **Think-Off Enforcement:** Always pair `FLARE_ALLOW_GREEDY=1` with `FLARE_CHAT_TEMPLATE_OVERRIDE` pointing to `templates/glm53-thinkoff-marked.jinja`.

## Repository Layout

- `assets/` — Flagship `hyperflare-m13-benchmark-card.png`, `tool-eval-bench-m13.png`, and dark-mode SVGs (`progression-chart.svg`, `streaming-demo.svg`, `prefill-kv-architecture.svg`).
- `benchmarks/` — Standalone OpenAI-compatible verification scripts (`check_think_off.py`, `bench_constrained_json.py`, `c1_c4_bench.py`, `mixed_itl_bench.py`, `cancel_and_n128k_bench.py`).
- `docs/` — `BUILD.md` (build, ABI-15, sync, export, systemd) and `BENCHMARKS.md` (full progression, streaming sweep, `tool-eval-bench`, and quality suites).
- `profiles/` — Drop-in `llm-switch` profiles (`m13` live + `m12` / `m10.1-vtd` rollback).
- `patches/` — Local delta patch index and upstream PR provenance.
- `scripts/` — `build-stack.sh`, `export-core.sh`, and `check-privacy.sh`.
- `systemd/` — Sanitized `flare-cluster.service` and `flare-rank1.service` unit templates.
- `templates/` — Hardened `glm53-thinkoff-marked.jinja` chat template.

## Verification Commands

Run against an isolated or idle endpoint before publishing updated metrics:

```bash
# 1. Think-off wire contract (expect 8/8, reasoning_tokens == 0)
python3 benchmarks/check_think_off.py --base-url http://127.0.0.1:8000/v1 --model spark-llm

# 2. Constrained JSON throughput (expect ~77-81 tok/s C1)
python3 benchmarks/bench_constrained_json.py --base-url http://127.0.0.1:8000 --model spark-llm

# 3. C1-C4 Prose / Code / Count throughput
python3 benchmarks/c1_c4_bench.py http://127.0.0.1:8000/v1/chat/completions spark-llm

# 4. Mixed-load ITL p95 (2x streaming decodes + 2x 34k cold prefills)
python3 benchmarks/mixed_itl_bench.py --url http://127.0.0.1:8000/v1 --model spark-llm --prefill-words 15000
```

## Public Repo Hygiene (MANDATORY)

- **Never commit personal or internal identifiers:** no private domains, local usernames, `/home/<real-user>` paths, internal hostnames, public IPs, or real link-local IPv6 GIDs. Use `<user>`, `<WORKER_HOST>`, `<EXPORT_TAG>`, and RFC-1918 lab subnets (`192.168.100.x`).
- **Always run the privacy guard before committing:**
  ```bash
  ./scripts/check-privacy.sh --all
  ```
- **Git Author Identity:** Ensure repo-local `user.name` and `user.email` use the public GitHub noreply identity before committing.
