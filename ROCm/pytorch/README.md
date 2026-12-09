# PyTorch (ROCm) for gfx803

PyTorch's ROCm build compiled for Polaris cards (gfx803): the right wave size, and int8 matrix products without hipBLASLt.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence.

**Tested on:** ROCm/pytorch `d70fd61bab71` (release/2.14) ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); built into both images of [tools/gfx803-build](../../tools/gfx803-build) and run on a Radeon RX 470 4 GB (2026-12-09): PyTorch's 471 distributed operations and DDP training across an RX 470 and an RTX 3080 are right; `torch.topk` faults in the 10.1 image, where its kernel is built at `-O0` ([why](../../tools/gfx803-build/README.md#where-current-stops)), and is right in the `next/` image ([results](../../tools/gfx803-build/README.md#tested)). Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `gfx803-c10-warp-size-wave64` | PyTorch baked a warp size of 32 into gfx803 kernels; Polaris is wave64-only |
| `gfx803-int8-gemm-rocblas` | `torch._int_mm` always failed on gfx803 (hipBLASLt only); falls back to rocBLAS where hipBLASLt has no kernels |

## Changed here

- `gfx803-c10-warp-size-wave64`: regenerated against the pinned commit with both changes. The source version declared 11 lines in a 16-line hunk, so `patch` applied only the `C10_WARP_SIZE_INTERNAL()` change and dropped the `C10_WARP_SIZE_LOWER/UPPER_BOUND` one, while its check still passed.

## Next: release/2.14 head

[next/](next) holds both patches ported to ROCm/pytorch `54d3518b6fe3` (release/2.14 on 2026-12-08, the torch
vLLM 0.35 requires), with its own [BASE](next/BASE); both merge unchanged and apply there. Built into the `next` image and run on the card ([results](../../tools/gfx803-build/README.md#tested)).

## Apply

```bash
bash patches/apply-gfx803-c10-warp-size-wave64.sh ~/pytorch
bash patches/apply-gfx803-int8-gemm-rocblas.sh ~/pytorch
```

Then build with `PYTORCH_ROCM_ARCH=gfx803`.
