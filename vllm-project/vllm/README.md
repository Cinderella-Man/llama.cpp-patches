# vLLM for gfx803

vLLM 0.29.0 on Polaris cards (gfx803), fp16 only (gfx803 has no bf16): its own GEMV/GEMM and decode-attention kernels and the routing to them.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence.

**Tested on:** vllm-project/vllm `v0.29.0` (`98dff2a`) ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); built into both images of [tools/gfx803-build](../../tools/gfx803-build) and run on a Radeon RX 470 4 GB (2026-12-09): vLLM 0.35 (`next/`) runs, Qwen3-0.6B at 67 tokens per second; vLLM 0.29 (this set) loads a model and passes its warm-up, then hangs at its first sampled token on `torch.topk` in the 10.1 image ([why](../../tools/gfx803-build/README.md#where-current-stops)) ([results](../../tools/gfx803-build/README.md#tested)). Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `0001-vllm-gfx803-...` | the changes of the source repository's vendored vLLM tree against v0.29.0 (20 files: 3 HIP kernels in `vllm/gfx803_kernels`, 4 new Python files, 11 changed files, the `.gitignore` line that keeps the kernels tracked); docs, tests and line-ending-only changes left out |

## Changed here

- The worker's forced exit 5 s after its parent dies (`multiproc_executor.py`) runs only on gfx803; the source forced it on every platform, NVIDIA included.

`patches/0002-...` is not about gfx803 either: vLLM 0.29's kernel warm-up imported the MiniMax-M3 model code for every
model, which imports torchvision, so an install without torchvision (this image) failed in the warm-up of any model.
It carries vLLM 0.35's guard back to 0.29 (import it only for a loaded MiniMax-M3 model on CUDA).

`patches/0003-...` fixes the gfx803 decode attention kernel for models with more than 4 query heads per KV head
(Yi-1.5-6B: 8; Qwen2.5-7B: 7; Qwen3-14B: 5). `gfx803_attn_split_kernel` is built with `__launch_bounds__(256, 4)` but
was launched with a 64-thread wavefront per query head of a KV head, so above 4 the block exceeded the bound and the
kernel did not run (`hipErrorLaunchFailure`, reported at a later call). A block now holds at most 4 rows and a KV head
with more spans several blocks; up to 4 the launch is the same as before. Checked on an RX 470 against a PyTorch
reference for 1, 2, 4, 5, 7, 8 and 16 query heads per KV head.

## Next: vLLM 0.35

[next/](next) holds the patch ported to vLLM `v0.35.0` (`4cc0dd4`), with its own [BASE](next/BASE): four
conflicts, resolved as its header says. vLLM 0.35 requires torch 2.14.0, which pairs with the PyTorch and Triton
`next/` sets. Built (in `gfx803-next/rocm10.2-ours`) and run on an RX 470 4 GB (2026-12-09: Qwen3-0.6B fp16, eager, 67 tokens/s decode, 736 tokens/s for a 768-token prompt; a 4 GB card needs a smaller batch budget, see below).

`next/patches/0002-...` is not about gfx803: vLLM 0.35 refuses pipeline parallelism with
`distributed_executor_backend="external_launcher"` (torchrun), which is how one model runs across two different
GPUs from two Python environments (a CUDA build and a ROCm build). It brings back what vLLM 0.29's runner had: the
last stage hands each step's output to every rank (when the step resolves, so async scheduling stays on), and every
rank plans the same KV block count. Tested on two RTX 3090s (Qwen3-0.6B: eager, CUDA graphs, a 20/8 layer split,
prefix caching, logprobs: every rank's tokens equal the single-GPU run), as fast as vLLM's own pipeline parallel
(392 tokens/s decode with CUDA graphs). It applies to plain vLLM v0.35.0 too, including an installed one: `patch -p1 -d <site-packages> < 0002-...patch`.

`next/patches/0003-...` is not about gfx803 either: vLLM 0.35's kernel warm-up runs the Qwen3-VL vision warm-up for
every model, which imports the Qwen3-VL model code and with it torchvision, so an install without torchvision (this
image) failed in the warm-up of any model. It returns early unless a Qwen3-VL model is loaded (vLLM main still has
the unguarded import).

`next/patches/0004-...` makes a gfx803 rank gather the way a CUDA rank does. On ROCm vLLM's `all_gather` goes
through torch's process group (a second NCCL communicator; faster on MI300), on CUDA through vLLM's PyNccl. With
one engine per rank (`external_launcher`) and an NVIDIA rank beside the RX 470 in one tensor-parallel group, the two
gathered in different communicators: the ROCm rank waited 600 s for one the CUDA rank never opened. gfx803 has no
AITER and its decode does not hinge on this call, so it gathers through PyNccl. With it, Qwen3-0.6B ran tensor
parallel across an RTX 3080 and an RX 470 (2026-12-09), every rank giving the RTX 3080's own token ids.

`next/patches/0005-...` fixes the gfx803 decode attention kernel for models with more than 4 query heads per KV head
(Yi-1.5-6B: 8; Qwen2.5-7B: 7; Qwen3-14B: 5). `gfx803_attn_split_kernel` is built with `__launch_bounds__(256, 4)` but
was launched with a 64-thread wavefront per query head of a KV head, so above 4 the block exceeded the bound and the
kernel did not run (`hipErrorLaunchFailure`, reported at a later call). A block now holds at most 4 rows and a KV head
with more spans several blocks; up to 4 the launch is the same as before. Checked on an RX 470 against a PyTorch
reference for 1, 2, 4, 5, 7, 8 and 16 query heads per KV head.

On a 4 GB card the default batch budget leaves no room for the attention kernel's spill memory: a 768-token prompt
failed with `hipErrorLaunchOutOfResources` (`_fwd_kernel`, 4 KB of private memory per thread, "Available Free mem :
0 MB"). `max_num_batched_tokens=1024` with 128 KV blocks (2,048 tokens) left it room: 3.6 of the 4 GB in use.

## Other AMD chips: vLLM 0.35 on an RX 6000 (gfx1030)

One command builds the image from these: [tools/vllm-rocm-build](../../tools/vllm-rocm-build).

[next/other-chips/](next/other-chips) holds what vLLM 0.35 built for another ROCm chip needs. Apply it instead of
`next/patches/0001`, `0004` and `0005`, which are the gfx803 port. Never together with `next/patches/0004-...`: both
change the same line.

`next/other-chips/0001-...` does for any ROCm chip what `next/patches/0004-...` does on gfx803, behind a variable.
With `VLLM_ROCM_ALL_GATHER_PYNCCL=1` a ROCm rank gathers through vLLM's PyNccl, as a CUDA rank does. Without it,
tensor parallel across an NVIDIA and an AMD card stops at the first logits gather: the ROCm rank waits 600 s for a
communicator the CUDA rank never opens. Unset, vLLM behaves as before. VRAMShare's `run-pair.sh` and `run-group.sh` set
it on both sides. It applies to plain v0.35.0, an installed one too: `patch -p1 -d <site-packages> < 0001-...patch`.

Tested on an RTX 3080 + Radeon RX 6800 XT (2026-12-10). The AMD side: vLLM v0.35.0 with `next/patches/0002-...`,
`0003-...` and this, built with `PYTORCH_ROCM_ARCH=gfx1030` on AMD's image
`rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`. That image also lacks PyTorch's own kernels for
gfx1030: every kernel fails with `invalid kernel file` until AMD's three packages `amd_torch_device_gfx1030`
(2.14.0+rocm10.2.0), `rocm_sdk_device_gfx1030` (10.2.0) and `amd_torchvision_device_gfx1030` (0.29.0+rocm10.2.0) from
`https://stable.repo.amd.com/rocm/whl-next` are installed in it. Qwen3-0.6B and Yi-1.5-6B fp16, tensor and pipeline
parallel across both cards: every rank's tokens equal the RX 6800 XT alone. Yi-1.5-6B fp16 generated 11 tokens/s on
the RX 6800 XT alone (llama.cpp's Vulkan backend: 35) until PyTorch's TunableOp was on: then 30 alone and 49 across
both cards ([how](../../tools/vllm-rocm-build/README.md#run-it-fast)).

## Apply

```bash
git -C ~/vllm switch --detach v0.29.0
git -C ~/vllm am --3way $PWD/patches/*.patch
```

Then build with `PYTORCH_ROCM_ARCH=gfx803` and compile the three kernels in `vllm/gfx803_kernels` with `hipcc --offload-arch=gfx803 -O3 -shared -fPIC` next to their loaders (the source repository's `scripts/build/vllm.sh` shows the names).
