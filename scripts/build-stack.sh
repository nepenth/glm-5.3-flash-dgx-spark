#!/usr/bin/env bash
# Assemble and build the hyperflare-m10.1-vtd stack on a DGX Spark / GB10 (SM121) node.
# Run on Rank 0 first, then tar-sync the built tree + .venv to Rank 1 so source_identity()
# is bit-for-bit identical across both nodes.
set -euo pipefail

DEST="${DEST:-$HOME/src/hyperflare-m10}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$(cd "${SCRIPT_DIR}/../patches" && pwd)"

mkdir -p "${DEST}/bin"
cd "${DEST}"

echo "=== 1. Clone upstream repositories ==="
test -d hyperflare-inference || git clone https://github.com/NVIDIA/hyperflare-inference.git
test -d hyperflare-recipes   || git clone https://github.com/local-inference-lab/hyperflare-recipes.git
test -d flashinfer           || git clone https://github.com/local-inference-lab/flashinfer.git

echo "=== 2. Checkout pinned base + merge upstream Ready-To-Merge PRs ==="
# hyperflare-inference: v0.7.4 + #968 #954 #939 #967 #953 + #880 (8/8 think-off) + #766 (Design A) + 3D VTD
pushd hyperflare-inference >/dev/null
git fetch origin --tags
git checkout -B m10.1-vtd 1204b6d
for pr in 968 954 939 967 953 880 766; do
  git fetch origin "pull/${pr}/head:pr-${pr}"
  git merge --no-edit "pr-${pr}"
done
git apply "${PATCH_DIR}/hyperflare-inference-m101-vtd-and-hooks.patch"
popd >/dev/null

# hyperflare-recipes: main + #300 #299 #305 #6 #311 #298 #204 #336 + PreparedVtdDFlash2Round
pushd hyperflare-recipes >/dev/null
git fetch origin
git checkout -B m10.1-vtd origin/main
for pr in 300 299 305 6 311 298 204 336; do
  git fetch origin "pull/${pr}/head:pr-${pr}"
  git merge --no-edit "pr-${pr}"
done
git apply "${PATCH_DIR}/hyperflare-recipes-m101-vtd-dflash2.patch"
popd >/dev/null

# flashinfer: main (includes #330 tk=128 LM head) + SM121 PRs + #397 (Ready To Merge)
pushd flashinfer >/dev/null
git fetch origin
git checkout -B m10.1-vtd origin/main
for pr in 348 335 336 352 320 321 322 323 349 354 355 356 397; do
  git fetch origin "pull/${pr}/head:pr-${pr}"
  git merge --no-edit "pr-${pr}"
done
popd >/dev/null

echo "=== 3. Build Rust release binary (flare-m10.1) & ABI-15 flare_heliopause ==="
pushd hyperflare-inference/flare-cli >/dev/null
cargo build --release
cp target/release/flare "${DEST}/bin/flare-m10.1"
popd >/dev/null

if [[ -d "${DEST}/.venv" ]]; then
  uv pip install --python "${DEST}/.venv/bin/python" --no-deps --reinstall "${DEST}/hyperflare-inference/heliopause"
  ln -sf "${DEST}/bin/flare-m10.1" "${DEST}/.venv/bin/flare"
fi

echo "Done! Binary ready at ${DEST}/bin/flare-m10.1"
echo "Verify ABI-15: ${DEST}/.venv/bin/python -c 'import flare_heliopause; assert flare_heliopause.roce_abi_version() == 15'"
