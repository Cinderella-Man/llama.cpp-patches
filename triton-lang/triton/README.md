# Triton (AMD backend) for gfx803

Triton kernels (vLLM's attention among them) compiled and run on Polaris cards (gfx803), which Triton's AMD backend rejects.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence.

**Tested on:** triton-lang/triton `675c59878aa2` ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); not yet built and run on an RX 470 by us. Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `gfx803-isa-family` | wire up the GCN3 ISA family so the AMD backend accepts gfx803 |
| `gfx803-dpp-broadcast-warpreduce` | warp reductions' cross-row broadcast through DPP, not the RDNA-only permlanex16 |
| `fold-true-cmpi-while-nested-in-for-hang` | a `while` loop inside a one-trip `for` loop hung the GPU (a range-analysis folding bug; every AMD target) |
| `gfx803-vdot-gate` | packed `v_dot` instructions only where they exist (gfx906 loses them too: slower, not wrong) |

## Changed here

Nothing: as in the source repository.

## Apply

In this order (as the source's build does):

```bash
for p in gfx803-isa-family gfx803-dpp-broadcast-warpreduce fold-true-cmpi-while-nested-in-for-hang gfx803-vdot-gate; do
  bash patches/apply-$p.sh ~/triton
done
```

`patches/README-source.md` is the source repository's own page about them.
