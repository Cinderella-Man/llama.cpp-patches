#!/bin/bash
# prepare.sh: assemble the build context $GFX803_BUILD/ctx (build.sh sets the folders up and calls this) from
#  - Schaka/rocm-gfx803 at 8fdcf7b ($GFX803_BUILD/src): the reviewed Dockerfiles and scripts this recipe reuses
#  - this repository's patches ($GFX803_BUILD/patches, with its REV file)
#  - this recipe's Dockerfiles and bake file ($GFX803_BUILD/recipe)
#  - vLLM v0.29.0 from upstream with the gfx803 patches applied
# SET=next: the `next/` sets instead (ROCm 10.2, PyTorch release/2.14 head, Triton 3.9, vLLM v0.35.0), context ctx-next
set -euo pipefail
G=${GFX803_BUILD:-$HOME/gfx803-build}; SET=${SET:-current}
if [ "$SET" = next ]; then C=$G/ctx-next; N=/next; VTAG=v0.35.0; else C=$G/ctx; N=; VTAG=v0.29.0; fi
[ "$(git -C $G/src rev-parse HEAD)" = 8fdcf7b1305d0cfc6fc8c1fc7b1bfb5f73494e78 ] || { echo "src is not at 8fdcf7b"; exit 1; }
rm -rf $C && mkdir -p $C/docker $C/scripts $C/patches
cp $G/src/docker/rocr-clr.Dockerfile $G/src/docker/rocblas.Dockerfile $G/src/docker/triton.Dockerfile $G/src/docker/vllm.Dockerfile $C/docker/
cp -a $G/src/scripts/clone-sparse.sh $G/src/scripts/git-pin.sh $G/src/scripts/gfx803-line.sh $G/src/scripts/lib $C/scripts/
mkdir -p $C/scripts/build && cp $G/src/scripts/build/{rocr-clr,rocblas,triton,pytorch,vllm}.sh $C/scripts/build/
cp $G/recipe/docker/*.Dockerfile $C/docker/ && cp $G/recipe/scripts/build/final-ours.sh $C/scripts/build/ && cp $G/recipe/docker-bake.hcl $C/
if [ "$SET" = next ]; then
  # rocm-systems 10.2: CLR includes "hrr/hrr_api_args.h" from a new project, projects/hrr, which the reused ROCr/CLR
  # Dockerfile's sparse checkout (written for 10.1) does not fetch
  sed -i 's|        projects/rocr-runtime projects/clr projects/hip$|        projects/rocr-runtime projects/clr projects/hip projects/hrr|' $C/docker/rocr-clr.Dockerfile
  grep -q "projects/hip projects/hrr" $C/docker/rocr-clr.Dockerfile || { echo "rocr-clr.Dockerfile: sparse list not extended"; exit 1; }
  # Triton 3.9 builds its Python bindings with nanobind (pinned in its pyproject.toml), 3.8 with pybind11
  sed -i 's|"pybind11>=2.13.1" build$|"pybind11>=2.13.1" "nanobind==2.10.2" build|' $C/docker/triton.Dockerfile
  grep -q '"nanobind==2.10.2"' $C/docker/triton.Dockerfile || { echo "triton.Dockerfile: nanobind not added"; exit 1; }
  # the reused vllm.sh labels the wheel with a fixed version (the tree has no .git): the next/ set is vLLM 0.35
  sed -i 's|"VLLM_VERSION_OVERRIDE=0.29.0+gfx803"|"VLLM_VERSION_OVERRIDE=0.35.0+gfx803"|' $C/scripts/build/vllm.sh
  grep -q '"VLLM_VERSION_OVERRIDE=0.35.0+gfx803"' $C/scripts/build/vllm.sh || { echo "vllm.sh: version label not set"; exit 1; }
fi
cp -a $G/patches/ROCm/rocm-systems$N/patches $C/patches/rocm-systems
# the reused rocr-clr.sh applies a fixed list of patches (Schaka's at 8fdcf7b): ours that it does not list join the
# end of its loop, in the series' order
for p in $(cat $G/patches/ROCm/rocm-systems$N/series); do
  grep -qE "^    $p( \\\\)?$" $C/scripts/build/rocr-clr.sh && continue
  python3 - "$C/scripts/build/rocr-clr.sh" "$p" <<'PY'
import sys
path, name = sys.argv[1], sys.argv[2]
t = open(path).read()
old = "    gfx803-tc-invalidate-acquire-mem\ndo"
assert t.count(old) == 1, "rocr-clr.sh: the patch loop is not the one this was written for"
open(path, "w").write(t.replace(old, "    gfx803-tc-invalidate-acquire-mem \\\n    " + name + "\ndo"))
PY
  grep -qE "^    $p$" $C/scripts/build/rocr-clr.sh || { echo "rocr-clr.sh: $p not added"; exit 1; }
done
cp -a $G/patches/ROCm/rocm-libraries$N/patches $C/patches/rocblas
cp -a $G/patches/ROCm/pytorch$N/patches $C/patches/pytorch
cp -a $G/patches/triton-lang/triton$N/patches $C/patches/triton
# vLLM: upstream tag + our patch, no .git in the context
if [ ! -d $G/vllm-upstream/.git ]; then
  git init -q $G/vllm-upstream && git -C $G/vllm-upstream remote add origin https://github.com/vllm-project/vllm.git
fi
git -C $G/vllm-upstream fetch -q --depth 1 origin tag $VTAG
git -C $G/vllm-upstream checkout -q -f $VTAG
[ "$(git -C $G/vllm-upstream rev-parse HEAD)" = "$(cut -d' ' -f1 $G/patches/vllm-project/vllm$N/BASE)" ] || { echo "vLLM tag is not the BASE commit"; exit 1; }
git -C $G/vllm-upstream -c user.name=build -c user.email=build@localhost am -q --3way $G/patches/vllm-project/vllm$N/patches/*.patch
git -C $G/vllm-upstream archive --format=tar --prefix=vllm/ HEAD | tar -C $C -xf -
git -C $G/vllm-upstream reset -q --hard $VTAG
printf 'vllm/.git\n' > $C/.dockerignore
echo "context ready: $(du -sh $C | cut -f1); patches $(cat $G/patches/REV 2>/dev/null)"
find $C -maxdepth 3 -type d | sort | head -30
