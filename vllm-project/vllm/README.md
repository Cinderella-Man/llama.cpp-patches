# vLLM for gfx803

vLLM 0.29.0 on Polaris cards (gfx803), fp16 only (gfx803 has no bf16): its own GEMV/GEMM and decode-attention kernels and the routing to them.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence.

**Tested on:** vllm-project/vllm `v0.29.0` (`98dff2a`) ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); not yet built and run on an RX 470 by us. Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `0001-vllm-gfx803-...` | the changes of the source repository's vendored vLLM tree against v0.29.0 (20 files: 3 HIP kernels in `vllm/gfx803_kernels`, 4 new Python files, 11 changed files, the `.gitignore` line that keeps the kernels tracked); docs, tests and line-ending-only changes left out |

## Changed here

- The worker's forced exit 5 s after its parent dies (`multiproc_executor.py`) runs only on gfx803; the source forced it on every platform, NVIDIA included.

`patches/0002-...` is not about gfx803 either: vLLM 0.29's kernel warm-up imported the MiniMax-M3 model code for every
model, which imports torchvision, so an install without torchvision (this image) failed in the warm-up of any model.
It carries vLLM 0.35's guard back to 0.29 (import it only for a loaded MiniMax-M3 model on CUDA).

## Next: vLLM 0.35

[next/](next) holds the patch ported to vLLM `v0.35.0` (`4cc0dd4`), with its own [BASE](next/BASE): four
conflicts, resolved as its header says. vLLM 0.35 requires torch 2.14.0, which pairs with the PyTorch and Triton
`next/` sets. Built (in `gfx803-next/rocm10.2-ours`), not yet run on an RX 470.

`next/patches/0002-...` is not about gfx803: vLLM 0.35 refuses pipeline parallelism with
`distributed_executor_backend="external_launcher"` (torchrun), which is how one model runs across two different
GPUs from two Python environments (a CUDA build and a ROCm build). It brings back what vLLM 0.29's runner had: the
last stage hands each step's output to every rank (when the step resolves, so async scheduling stays on), and every
rank plans the same KV block count. Tested on two RTX 3090s (Qwen3-0.6B: eager, CUDA graphs, a 20/8 layer split,
prefix caching, logprobs: every rank's tokens equal the single-GPU run), as fast as vLLM's own pipeline parallel
(392 tokens/s decode with CUDA graphs). It applies to plain vLLM v0.35.0 too, including an installed one: `patch -p1 -d <site-packages> < 0002-...patch`.

## Apply

```bash
git -C ~/vllm switch --detach v0.29.0
git -C ~/vllm am --3way $PWD/patches/*.patch
```

Then build with `PYTORCH_ROCM_ARCH=gfx803` and compile the three kernels in `vllm/gfx803_kernels` with `hipcc --offload-arch=gfx803 -O3 -shared -fPIC` next to their loaders (the source repository's `scripts/build/vllm.sh` shows the names).
