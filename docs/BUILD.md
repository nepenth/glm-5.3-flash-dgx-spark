# Build, Export & Deployment Guide (`hyperflare-m10.1-vtd`)

This guide walks through reproducing the **`hyperflare-m10.1-vtd`** stack on a **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** cluster connected over dual-rail 200GbE ConnectX-7 RoCEv2.

> **Environment Note:** Community-validated Hyperflare `GLM-5.3-Flash` TP2 runs on 2× GB10 SM121 over dual-rail RoCEv2 (upstream targets TP4). All measurements come from verified production and isolated-window runs on dual GB10 hardware.

---

## Prerequisites

- **Hardware:** 2× DGX Spark / GB10 nodes (`Node 0` = Head/Rank 0, `Node 1` = Worker/Rank 1) with direct QSFP 200GbE ConnectX-7 RoCEv2 links (example RFC 1918 point-to-point subnet: `192.168.100.10` ↔ `192.168.100.11`).
- **OS & Drivers:** NVIDIA DGX OS (Ubuntu 24.04 aarch64), CUDA 13.x toolchain, Rust toolchain (`cargo` 1.85+), `uv`, Python 3.12, and `rdma-core` / `ibverbs`.
- **Disk Space:**
  - ~120 GiB free on **local NVMe** per node for the exported TP2 core (~88 GiB per shard) plus 50 GiB for the persistent ZKV1 prefix cache (`/var/cache/flare/prefix-cache`).
  - Source HF checkpoint accessible on Node 0 during export (local NVMe or read-only NFS mount — **zero NFS is used at runtime** once exported).
- **Checkpoints (100% Unmodified NVFP4):**
  - Primary: `DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated`
  - Stock drop-in alternative: `nvidia/GLM-5.3-Flash-FP4-Local`

---

## Step 1: Assemble & Build the Stack on Node 0

Clone this repository on **Node 0** and run [`scripts/build-stack.sh`](../scripts/build-stack.sh):

```bash
git clone https://github.com/nepenth/glm-5.3-flash-dgx-spark.git
cd glm-5.3-flash-dgx-spark

DEST="$HOME/src/hyperflare-m10" ./scripts/build-stack.sh
```

What `build-stack.sh` does:
1. Clones `NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, and `local-inference-lab/flashinfer`.
2. Checks out pinned base commits and merges the verified upstream PRs (including `hyperflare-inference#880` [open], `#766` [superseded by merged `#1008`], `hyperflare-recipes#336` [merged], and `flashinfer#397` [merged]).
3. Applies the local `m10.1-vtd` delta patches from [`patches/`](../patches/README.md):
   - `patches/hyperflare-inference-m101-vtd-and-hooks.patch` (3D VTD grammar masks + survival/width-cap/readback coalescing)
   - `patches/hyperflare-recipes-m101-vtd-dflash2.patch` (`PreparedVtdDFlash2Round` + MXFP8-only DFlash2 drafter wiring)
4. Builds the Rust release binary `flare-m10.1` (`cargo build --release`).
5. Reinstalls the ABI-15 `flare_heliopause` wheel into `${DEST}/.venv` when present.

### Setting Up `${DEST}/.venv` (First-Time Build)

If you do not already have a Hyperflare `.venv` under `${DEST}/.venv`, create it using `uv` following upstream `hyperflare-inference` instructions, then wire the editable `flashinfer` and `hyperflare-recipes` trees via `.pth` rather than `uv pip install -e`:

> **Important Pitfall (`uv pip install -e flashinfer`):** Running `uv pip install -e flashinfer` in a fresh venv can trigger a long ninja/JIT metadata rebuild or deadlock if `3rdparty` submodules aren't initialized. Instead, ensure `git submodule update --init --recursive` is complete inside `flashinfer/` and point `.venv/lib/python3.12/site-packages/flashinfer.pth` to `${DEST}/flashinfer` (and `hyperflare_recipes.pth` to `${DEST}/hyperflare-recipes`).

Verify **ABI-15** and clean imports before syncing to Node 1:

```bash
$HOME/src/hyperflare-m10/.venv/bin/python -c \
  "import flare_heliopause, flashinfer, hyperflare_recipes; \
   assert flare_heliopause.roce_abi_version() == 15, flare_heliopause.roce_abi_version(); \
   print('ABI-15 OK:', flare_heliopause.__file__)"
```

---

## Step 2: Sync Node 0 → Node 1 (Bit-for-Bit Identity)

Hyperflare checks `source_identity()` across ranks during rendezvous. Both nodes must have **identical** `bin/flare-m10.1`, `hyperflare-inference/`, `hyperflare-recipes/`, `flashinfer/`, and `.venv/` trees:

```bash
# On Node 0 (replace <WORKER_HOST> with your Node 1 hostname/IP):
rsync -aHAX --delete \
  --exclude 'target/' \
  --exclude '.git/' \
  "$HOME/src/hyperflare-m10/" "<WORKER_HOST>:$HOME/src/hyperflare-m10/"

# Copy the hardened think-off chat template onto both nodes:
cp templates/glm53-thinkoff-marked.jinja "$HOME/glm53-c6-thinkoff-marked.jinja"
scp templates/glm53-thinkoff-marked.jinja "<WORKER_HOST>:$HOME/glm53-c6-thinkoff-marked.jinja"
```

Verify ABI-15 on Node 1 as well:

```bash
ssh <WORKER_HOST> "$HOME/src/hyperflare-m10/.venv/bin/python -c 'import flare_heliopause; assert flare_heliopause.roce_abi_version() == 15; print(\"Rank 1 ABI-15 OK\")'"
```

---

## Step 3: Export the TP2 Local NVMe Core

Run `scripts/export-core.sh` simultaneously on both nodes (start **Rank 1** first so it listens/waits cleanly, then **Rank 0**):

```bash
# Terminal 1 — Node 1 (Worker / Rank 1):
RANK=1 RENDEZVOUS=192.168.100.10:29500 ./scripts/export-core.sh

# Terminal 2 — Node 0 (Head / Rank 0):
RANK=0 \
RENDEZVOUS=192.168.100.10:29500 \
MODEL_DIR=/mnt/models/nvidia--GLM-5.3-Flash-FP4-Local \
REPO_ID=nvidia/GLM-5.3-Flash-FP4-Local \
./scripts/export-core.sh
```

Key export flags baked into `export-core.sh`:
- `FLARE_DFLASH2_ONLINE_MXFP8=1` — quantizes **only** the 5-layer DFlash2 drafter body to MXFP8; target NVFP4 weights are untouched.
- `--speculative-method dflash2 --mtp-draft-tokens 7 --speculative-token-capacity 128` — DFlash2 `w=8` with 3D VTD support.
- `--draft-head-quantization nvfp4` — keeps the draft LM head compact and fast on SM121.
- `--prefill-chunk-size 8192 --row-shard-prefill --row-shard-attention` — enables `#299` RoCE 8k 2-microbatch pipelined prefill (`2,692 tok/s` @ 64k).
- `--max-concurrency 4 --image-concurrency 4` — captures 43 CUDA graphs covering C1–C4 text + multimodal vision.

Export writes a timestamped core ref (e.g. `nvidia--GLM-5.3-Flash-FP4-Local@gb10-tp2-YYYYMMDDHHMM`) onto local NVMe on **both** nodes (`/var/cache/flare/cores/`).

---

## Step 4: Deploy Production `systemd` Services (FHS System Paths)

Never localize `systemd` services, runtime binaries, templates, or caches to `/home/<user>`. Create a dedicated `nologin` system user `flare` (`HOME=/var/lib/flare`, `XDG_CACHE_HOME=/var/cache`) on both nodes and install runtime artifacts into standard FHS paths (`/opt/flare/bin/`, `/opt/flare/templates/`, `/var/cache/flare`, `/var/lib/flare`):

```bash
# On BOTH Node 0 and Node 1:
sudo useradd --system --home-dir /var/lib/flare --create-home --shell /usr/sbin/nologin flare
sudo install -d -o root -g flare -m 0755 /opt/flare/bin /opt/flare/templates
sudo install -d -o flare -g flare -m 0750 /var/cache/flare /var/lib/flare/.cache /var/lib/flare/.config
sudo ln -sfn /var/cache/flare /var/lib/flare/.cache/flare
sudo install -o root -g flare -m 0755 "$HOME/src/hyperflare-m12/bin/flare-m12" /opt/flare/bin/flare-m12
sudo install -o root -g flare -m 0644 templates/glm53-thinkoff-marked.jinja /opt/flare/templates/glm53-thinkoff-marked.jinja
```

Sanitized unit templates are provided in [`systemd/flare-cluster.service`](../systemd/flare-cluster.service) (Node 0) and [`systemd/flare-rank1.service`](../systemd/flare-rank1.service) (Node 1).

1. Replace `<EXPORT_TAG>`, `<LOCAL_EXPORT_KEY>`, and `192.168.100.10:29500` in both unit files with your exported core ref, local trust key, and head RoCE IP.
2. Install and enable on **Node 1 first**, then **Node 0**:

```bash
# Node 1:
sudo cp systemd/flare-rank1.service /etc/systemd/system/flare-rank1.service
sudo systemctl daemon-reload
sudo systemctl enable --now flare-rank1.service

# Node 0:
sudo cp systemd/flare-cluster.service /etc/systemd/system/flare-cluster.service
sudo systemctl daemon-reload
sudo systemctl enable --now flare-cluster.service
```

### Tuning `--memory-limit` (Co-Hosted vs. Dedicated Hot KV Pool)

On unified-memory GB10 nodes (`123 GiB` Linux usable RAM per node; `88.25 GiB` used by NVFP4 weights + MXFP8 DFlash2 + 43 CUDA graphs), `--memory-limit -<N>G` sets how much RAM Flare leaves untouched for Linux and co-hosted workloads. At GLM-5.3's measured KV density (**`~338k tokens/GiB`**, or `~3.10 KB/token`), every extra `1 GiB` allocated to Flare adds `~338k` hot GPU KV tokens:

| Deployment Profile | `--memory-limit` | Hot GPU KV Pool | Hot KV Tokens | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Co-Hosted Production** *(default in repo)* | `-14G` | **`14.3 GiB`** *(measured)* | **`4.84M`** (`4,837,376`, `137` slots) | Intentionally capped for ~4.4 GiB co-hosted TTS/STT + `7.2+ GiB` free RAM on Node 1 |
| **Dedicated LLM (Conservative)** | `-7G` | `~21.3 GiB` *(projected)* | **`~7.2M`** | Leaves ~7 GiB OS reserve; zero co-hosted GPU services |
| **Dedicated LLM (Max Hot KV)** | `-4G` | `~24.3 GiB` *(projected)* | **`~8.2M`** | Matches `7.39M` measured unconstrained on `m6.1` before adding `-14G` |

> **Startup-ordering tip (co-hosted):** Because `--memory-limit -14G` computes the KV pool from *currently available* memory at startup, start `flare-rank1.service` **before** co-hosted GPU/RAM services on Node 1. Starting co-hosted services first shrinks Flare's KV pool to ~4.5 GiB (~1.52M tokens — `3.17×` less hot KV capacity).

Cold `systemd` startup time from local NVMe is **`38.8–40.7 s`** to `/v1/models` HTTP 200.

---

## Step 5: Smoke Test & Rollback

```bash
# 1. Model readiness
curl -s http://127.0.0.1:8000/v1/models | jq .

# 2. Think-off discipline (must pass 8/8 with reasoning_tokens == 0)
python3 benchmarks/check_think_off.py --base-url http://127.0.0.1:8000/v1 --model spark-llm

# 3. 3D VTD constrained JSON speed (~76 tok/s)
python3 benchmarks/bench_constrained_json.py --base-url http://127.0.0.1:8000 --model spark-llm
```

If you use [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch), drop [`profiles/glm53-abliterated-m13-flare.conf`](../profiles/glm53-abliterated-m13-flare.conf) into `/etc/llm-switch/profiles/` and run `llm-switch validate glm53-abliterated-m13-flare` / `llm-switch switch glm53-abliterated-m13-flare` to manage switching and rollback cleanly.
