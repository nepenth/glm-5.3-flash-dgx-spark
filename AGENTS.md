# AGENTS.md — Coding Agent Guide for `glm-5.3-flash-dgx-spark`

This repository documents and packages our production **`hyperflare-m12`** serving recipe for **GLM-5.3-Flash (100% unmodified 4-bit NVFP4)** on **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** clusters connected over dual-rail 200GbE ConnectX-7 RoCEv2.

## Quick Orientation

- **Primary Model:** `DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated` (drop-in compatible with stock `nvidia/GLM-5.3-Flash-FP4-Local`).
- **Active Release:** **`hyperflare-m12`** (supersedes `m10.1-vtd`, `m9.1-dflash2`, `m7rt`, and `m5`).
- **Qualification Label (REQUIRED):** Always label 2× GB10 GLM-5.3 TP2 benchmarks and configs **`TP2 unqualified`** (upstream targets TP4).
- **Zero External Comparisons:** Keep this repo standalone. Do not add comparative tables, claims, or references to other users’ recipes, engines, or quantization labs.

## Core Architecture (`hyperflare-m12`)

1. **Unmodified 4-bit NVFP4 Target Weights + MXFP8 DFlash2 (`w=8`) + NVFP4 Draft Head:** Never quantize target weights below NVFP4.
2. **Option-A In-Graph TP2 Grammar Broadcast:** Rank-0-authoritative `PreparedBroadcast` of `(row_mask_index, masks)` inside `PreparedVocabularySoftmax` (eliminates cross-rank mask drift across TP=2).
3. **Zero-Rollback Speculative Grammar (`Matcher::clone()`):** Works around upstream `llguidance-1.9.1` `earley/parser.rs:1066-1067` `rollback()` state corruption (`30/30` concurrent `C=2`/`C=4` `json_object` passes).
4. **3-Stratum KV `DecodeCostModel` + Idle Probing (`NVIDIA/hyperflare-inference#1049`):** Idle-only lower-KV probing (`feedback = true` only when `submissions.is_empty()`) prevents `batch=4` from locking at reduced draft width.
5. **Runtime Storage & KV Invariants:**
   - **Zero NFS at runtime:** Exported core + `50G` ZKV1 persistent NVMe prefix cache live on local NVMe on both nodes (`TimeoutStopSec=105` paired with `--prefix-cache-drain-on-shutdown=90s`).
   - **Memory Budget:** `--memory-limit -14G` intentionally caps hot GPU KV at `14.3 GiB` (`4.83M` tokens, `137` slots) for co-hosted Node-1 services; dedicated LLM clusters (`-7G` to `-4G`) scale to `~7.2M–8.2M` hot GPU KV tokens (`~338k tok/GiB`).
   - **Startup Ordering (Co-Hosted):** Start `flare-rank1.service` on Node 1 *before* co-hosted GPU/RAM services so Flare claims the full `14.3 GiB` KV pool.
   - **Think-Off Enforcement:** Always pair `FLARE_ALLOW_GREEDY=1` with `FLARE_CHAT_TEMPLATE_OVERRIDE` pointing to `templates/glm53-thinkoff-marked.jinja`.

## Repository Layout

- `assets/` — Flagship `hyperflare-m12-benchmark-card.png`, `tool-eval-bench-m12.png`, and dark-mode SVGs (`progression-chart.svg`, `streaming-demo.svg`, `prefill-kv-architecture.svg`).
- `benchmarks/` — Standalone OpenAI-compatible verification scripts (`check_think_off.py`, `bench_constrained_json.py`, `c1_c4_bench.py`, `mixed_itl_bench.py`, `cancel_and_n128k_bench.py`).
- `docs/` — `BUILD.md` (build, ABI-15, sync, export, systemd) and `BENCHMARKS.md` (full progression, streaming sweep, `tool-eval-bench`, and quality suites).
- `profiles/` — Drop-in `llm-switch` profiles (`m12` live + `m10.1-vtd` rollback).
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
