# rocBLAS (Tensile) for gfx803

Correct GEMMs from rocBLAS on Polaris cards (gfx803): AMD's rocBLAS has no gfx803 kernels, and its Tensile assembly kernels miscompute on it without these.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence.

**Tested on:** ROCm/rocm-libraries `39d8d60365d2` (release/therock-10.1) ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); not yet built and run on an RX 470 by us. Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `wgm-miscompute-source` | Tensile: force WorkGroupMapping=1 for gfx803 assembly solutions (WGM>1 miscomputes on gfx803) |
| `small-gemm-assembly-miscompute` | gfx803's tuned assembly GEMMs miscompute when every dimension is small: those shapes go to a HIP kernel |
| `tensile-gfx803-fp16-nond16` | fp16 assembly GEMMs on gfx803 in a one-fp16-per-register mode (no d16 loads on GCN3); `r9nano_Cijk_Ailk_Bljk_HB.yaml` is its logic file |

## Changed here

Nothing: as in the source repository.

## Next: ROCm 10.2

[next/](next) holds the same three patches ported to rocm-libraries `8faffed0f978` (release/therock-10.2), with
its own [BASE](next/BASE); all merge unchanged and apply there (checked 2026-12-08); the `r9nano` logic folder
still exists. Not yet built or run.

## Apply

`wgm-miscompute-source.sh` and `tensile-gfx803-fp16-nond16.sh` take the rocm-libraries root, `small-gemm-assembly-miscompute.sh` takes `projects/rocblas`; copy `patches/r9nano_Cijk_Ailk_Bljk_HB.yaml` to `projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/r9nano/`, then build rocBLAS for `gfx803` (`rmake.py -a gfx803 --no_hipblaslt`).

Left out on purpose: the source repository's SGEMM `LD_PRELOAD` shim (it intercepts every fp32 GEMM in every process; a review found wrong results for conjugate-transpose calls and broken device pointer mode).
