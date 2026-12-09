#!/bin/bash
# build.sh: a ROCm + PyTorch + vLLM image for Radeon RX 470/480/570/580 (gfx803), built from upstream sources with this
# repository's patches; every source pinned by commit, the base image by digest. Nothing is pushed anywhere: the
# image lands in the local Docker.
#
# usage: tools/gfx803-build/build.sh next|current
#   next     ROCm 10.2, PyTorch release/2.14, Triton 3.9, vLLM 0.35   ->  gfx803-next/rocm10.2-ours:latest
#   current  ROCm 10.1, PyTorch 2.14, Triton 3.8, vLLM 0.29           ->  gfx803-local/rocm10.1-ours:latest
#            (its torch.topk is built at -O0 and faults on the card: use next for vLLM's sampling)
#   GFX803_BUILD           the work folder (default ~/gfx803-build)
#   BUILD_PARALLEL_LEVEL   compile jobs (default 20)
#   DRY=1                  everything up to the build, then Docker's plan for it (tags, pinned arguments)
# Needs Docker with buildx, git, and a machine to compile on (no GPU needed): several hours the first time, minutes to
# half an hour after a patch changes (Docker's build cache).
set -euo pipefail
SET=${1:-}
case $SET in next|current) ;; *) sed -n 2,15p "$0"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
G=${GFX803_BUILD:-$HOME/gfx803-build}; export GFX803_BUILD=$G
mkdir -p "$G"

# 1. the Dockerfiles and build scripts reused from Schaka/rocm-gfx803, at the reviewed commit
SRC_REV=8fdcf7b1305d0cfc6fc8c1fc7b1bfb5f73494e78
[ -d "$G/src/.git" ] || git clone -q https://github.com/Schaka/rocm-gfx803.git "$G/src"
git -C "$G/src" cat-file -e "$SRC_REV^{commit}" 2>/dev/null || git -C "$G/src" fetch -q origin
git -C "$G/src" checkout -q -f "$SRC_REV"

# 2. this repository's patches, as committed (edits not yet committed are not built)
REV=$(git -C "$REPO" rev-parse --short HEAD)
rm -rf "$G/patches" && mkdir -p "$G/patches"
git -C "$REPO" archive HEAD | tar -x -C "$G/patches"
echo "gfx803 $REV" > "$G/patches/REV"

# 3. this recipe, then the build context (vLLM from upstream with the patches applied)
rm -rf "$G/recipe" && cp -a "$HERE" "$G/recipe"
SET=$SET bash "$G/recipe/prepare.sh"
export PATCHES_REV=$REV
if [ "$SET" = next ]; then
  cd "$G/ctx-next"
  export BASE_IMAGE="rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab"
  export ROCM_SYSTEMS_SHA=43fa692e568e65a1fb84f2d1c74415b042839f10 ROCM_LIBRARIES_SHA=8faffed0f978198ccf6fcfbd57e8db6afc83f35f
  export PYTORCH_SHA=54d3518b6fe3318ad986a208010829b457d50826 TRITON_REF=0a6e13e6e31f18fa75a17ac72dee0dd1bcb507b8
  # TensorTopK at -O3: ROCm 10.2's compiler finishes it for gfx803, 10.1's does not above -O0
  export GFX803_LINE=rocm10.2 TAG_PREFIX=gfx803-next TENSOR_TOPK_OPT_LEVEL=-O3
  IMG=gfx803-next/rocm10.2-ours:latest
else
  cd "$G/ctx"
  IMG=gfx803-local/rocm10.1-ours:latest
fi

# 4. the image
if [ "${DRY:-0}" = 1 ]; then docker buildx bake --print final; exit 0; fi
docker buildx bake --progress=plain final 2>&1 | tee "$G/bake-$SET.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "build failed: $G/bake-$SET.log"; exit 1; }
docker run --rm --network none --entrypoint cat "$IMG" /opt/rocm/.gfx803-line
echo "built: $IMG ($(docker image inspect "$IMG" --format '{{.Id}}' | cut -c8-19))"
