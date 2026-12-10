#!/bin/bash
# build.sh: vLLM 0.35.0 for an AMD chip that AMD's vLLM image leaves out (default gfx1030: Radeon RX 6800, 6800 XT,
# 6900 XT), as a Docker image on AMD's vLLM image, from vLLM's v0.35.0 with this repository's patches and AMD's
# PyTorch kernel packages for the chip. Nothing is pushed anywhere: the image lands in the local Docker.
#
# usage: tools/vllm-rocm-build/build.sh [gfx]          ->  vllm-rocm/vllm:0.35-<gfx>
#   VLLM_ROCM_BUILD   the work folder (default ~/vllm-rocm-build)
#   MAX_JOBS          compile jobs (default 16)
#   VLLM_SRC          an existing vLLM clone to take the v0.35.0 tag from (default: a fresh shallow clone)
#   NETWORK=none      build without network: needs <work>/ctx/extra/*.whl and <work>/ctx/triton_kernels/ in place
#   DRY=1             prepare and patch everything, then stop before the build
# Needs Docker, git, curl, patch; AMD's image (about 23 GB to download); no GPU.
set -euo pipefail
GFX=${1:-gfx1030}
case $GFX in gfx[0-9]*) ;; *) sed -n 2,13p "$0"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
P=$REPO/vllm-project/vllm/next
W=${VLLM_ROCM_BUILD:-$HOME/vllm-rocm-build}; C=$W/ctx
mkdir -p "$C/wheels" "$C/extra" "$C/triton_kernels"

# 1. AMD's PyTorch kernels for the chip: one package per chip on AMD's index, the image has none for gfx1030
get() {  # <url> <file>: download once
  [ -s "$2" ] && return 0
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}
find "$C/wheels" -name '*.whl' ! -name "*_${GFX}-*" -delete
B=https://stable.repo.amd.com/rocm
get "$B/pytorch/whl-next/amd-torch-device-$GFX/amd_torch_device_$GFX-2.14.0%2Brocm10.2.0-cp314-cp314-linux_x86_64.whl" \
    "$C/wheels/amd_torch_device_$GFX-2.14.0+rocm10.2.0-cp314-cp314-linux_x86_64.whl"
get "$B/core/whl-next/rocm-sdk-device-$GFX/rocm_sdk_device_$GFX-10.2.0-py3-none-linux_x86_64.whl" \
    "$C/wheels/rocm_sdk_device_$GFX-10.2.0-py3-none-linux_x86_64.whl"
get "$B/pytorch/whl-next/amd-torchvision-device-$GFX/amd_torchvision_device_$GFX-0.29.0%2Brocm10.2.0-cp314-cp314-linux_x86_64.whl" \
    "$C/wheels/amd_torchvision_device_$GFX-0.29.0+rocm10.2.0-cp314-cp314-linux_x86_64.whl"
echo "AMD's kernel packages for $GFX:"; ls -l "$C/wheels"

# 2. vLLM v0.35.0, then the patches: next/patches/0002 (pipeline parallel with one engine per card), 0003 (the warm-up
#    without torchvision), next/other-chips/* (tensor parallel beside an NVIDIA card). Not 0001/0004/0005: gfx803 only.
TAG=v0.35.0; SHA=4cc0dd4cb95e7cbe783e2532778520cfda95b914
if [ -z "${VLLM_SRC:-}" ]; then
  VLLM_SRC=$W/vllm
  [ -d "$VLLM_SRC/.git" ] || git clone -q --depth 1 -b $TAG https://github.com/vllm-project/vllm.git "$VLLM_SRC"
fi
[ "$(git -C "$VLLM_SRC" rev-parse "$TAG^{commit}")" = $SHA ] || { echo "$TAG in $VLLM_SRC is not $SHA"; exit 1; }
rm -rf "$C/vllm-src" && mkdir -p "$C/vllm-src"
git -C "$VLLM_SRC" archive --format=tar $TAG | tar -x -C "$C/vllm-src"
for f in "$P"/patches/0002-*.patch "$P"/patches/0003-*.patch "$P"/other-chips/*.patch; do
  patch -p1 --forward --batch --quiet -d "$C/vllm-src" < "$f" || { echo "does not apply: $f"; exit 1; }
  echo "applied: ${f#$REPO/}"
done
echo "patches at Cinderella-Man/patches@$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo "(not a clone)")"
[ -n "${DRY:-}" ] && { echo "DRY: context ready in $C, not built"; exit 0; }

# 3. the image
IMG=vllm-rocm/vllm:0.35-$GFX
docker build ${NETWORK:+--network "$NETWORK"} --build-arg GFX="$GFX" --build-arg MAX_JOBS="${MAX_JOBS:-16}" \
  -f "$HERE/Dockerfile" -t "$IMG" "$C"
echo "built: $IMG ($(docker image inspect --format '{{.Id}}' "$IMG" | cut -c8-19))"
