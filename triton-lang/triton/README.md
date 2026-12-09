# Triton (AMD backend) for gfx803

Triton kernels (vLLM's attention among them) compiled and run on Polaris cards (gfx803), which Triton's AMD backend rejects.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence.

**Tested on:** triton-lang/triton `675c59878aa2` ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); built into both images of [tools/gfx803-build](../../tools/gfx803-build) and run on a Radeon RX 470 4 GB (2026-12-09): vLLM's Triton kernels compile and run on the card in both images; vLLM 0.35 across the card and an RTX 3080 gives the RTX 3080's own tokens ([results](../../tools/gfx803-build/README.md#tested)). Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `gfx803-isa-family` | wire up the GCN3 ISA family so the AMD backend accepts gfx803 |
| `gfx803-dpp-broadcast-warpreduce` | warp reductions' cross-row broadcast through DPP, not the RDNA-only permlanex16 |
| `fold-true-cmpi-while-nested-in-for-hang` | a `while` loop inside a one-trip `for` loop hung the GPU (a range-analysis folding bug; every AMD target) |
| `gfx803-vdot-gate` | packed `v_dot` instructions only where they exist (gfx906 loses them too: slower, not wrong) |

## Changed here

Nothing: as in the source repository.

## Next: Triton 3.9 (PyTorch 2.14's pin)

[next/](next) holds the four patches ported to triton-lang/triton `0a6e13e6e31f` (release/3.9.x, the commit
ROCm/pytorch release/2.14 pins), with its own [BASE](next/BASE); all apply there (checked 2026-12-08).
Built into the `next` image and run on the card ([results](../../tools/gfx803-build/README.md#tested)).

- `gfx803-vdot-gate`: Triton 3.9 has no RDNA1/RDNA2 family and adds RDNA4m. `supportsVDot()` is now false for
  GCN3 alone, so the patch changes nothing on a card upstream supports (the version above also turned the packed
  path off on gfx906, copying Triton 3.6's list). `isLegalFMAForm` keeps 3.9's i8 rule (no `k % 4` test) inside
  the guard.
- Every `switch` on the ISA family in 3.9's AMD backend has a `default:` or handles GCN3, so the added family
  passes `-Werror`.

## Apply

In this order (as the source's build does):

```bash
for p in gfx803-isa-family gfx803-dpp-broadcast-warpreduce fold-true-cmpi-while-nested-in-for-hang gfx803-vdot-gate; do
  bash patches/apply-$p.sh ~/triton
done
```

`patches/README-source.md` is the source repository's own page about them.
