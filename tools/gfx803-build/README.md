# A ROCm, PyTorch and vLLM image for the Radeon RX 470/480/570/580 (gfx803)

- **What you get:** a Docker image in which PyTorch 2.14 and vLLM 0.35 (or 0.29) run on a Radeon RX 400/500-series
  card. AMD's own builds left these cards out years ago. The image is built here from the projects' upstream sources
  with this repository's patches, so every change in it can be read.
- **Who it is for:** you have an RX 470, 480, 570 or 580 and want PyTorch or vLLM on it: alone, or beside an NVIDIA
  card with VRAMShare's NCCL bridge.
- **What you need first:** Docker with `buildx`, `git`, and a machine to compile on (it needs no GPU). The first build
  takes several hours on a 24-thread machine; after a patch changes, Docker's cache brings it down to about half an
  hour. The image is 38 GB, and the build's intermediate layers take several times that.

## Build

```bash
git clone -b gfx803 https://github.com/Cinderella-Man/patches.git
patches/tools/gfx803-build/build.sh next
```

Expected, at the end: a line `line=rocm10.2 stage=final rev=Cinderella-Man/patches@<commit> ...` and
`built: gfx803-next/rocm10.2-ours:latest (<image id>)`.

`build.sh current` builds the older set (ROCm 10.1, vLLM 0.29) as `gfx803-local/rocm10.1-ours:latest`. Its `torch.topk`
is built without optimisation (ROCm 10.1's compiler never finished it otherwise) and faults on the card, so vLLM's
sampling hangs there: use `next`.

What it does: it fetches the Dockerfiles and build scripts it reuses from Schaka/rocm-gfx803 at the commit they were
reviewed at (`8fdcf7b`), copies this repository's patches as committed, applies the vLLM patches to vLLM's release
tag, and builds every stage from a pinned commit. Work folder: `~/gfx803-build` (`GFX803_BUILD` to change it).

## Move it to the machine with the card

When you built on another machine:

```bash
docker save gfx803-next/rocm10.2-ours:latest | zstd -T0 -9 | ssh <card-machine> 'zstd -d | docker load'
```

Expected on the card's machine: `Loaded image: gfx803-next/rocm10.2-ours:latest`.

## Run it

An RX 400/500 card needs three settings on Linux 7.0, or large copies fault and a lost interrupt can hang a program:

```bash
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined \
  -e GPU_PINNED_MIN_XFER_SIZE=100000 -e HSA_ENABLE_SDMA=0 -e HSA_ENABLE_INTERRUPT=0 \
  gfx803-next/rocm10.2-ours:latest python3 -c "import torch; print(torch.cuda.get_device_name(0))"
```

Expected: `AMD Radeon RX 470 Graphics` (or your card's name).

For vLLM on the card:

- **fp16 only.** The card has no bf16; vLLM picks fp16 by itself on it.
- **4 GB cards:** `max_num_batched_tokens=1024` and a small KV cache (`num_gpu_blocks_override=128`). With vLLM's
  defaults a long prompt fails with `hipErrorLaunchOutOfResources`: the attention kernel finds no memory left for its
  work space.
- **Llama-architecture models** (Llama, Yi, Mistral-style checkpoints): `hf_overrides={"architectures":
  ["MistralForCausalLM"]}` runs them on vLLM's own code. vLLM 0.35 otherwise sends them to its Transformers backend,
  which is slower on this card (50 against 67 tokens per second with Qwen3-0.6B).

## What is inside (`next`)

ROCm 10.2 (runtime and rocBLAS with the gfx803 patches), PyTorch from ROCm's `release/2.14`, Triton 3.9, vLLM 0.35.0
with every patch in [`vllm-project/vllm/next/patches`](../../vllm-project/vllm/next/patches), `amdsmi` on the Python
path. Every pin is in [`build.sh`](build.sh) and [`docker-bake.hcl`](docker-bake.hcl); the image records them in
`/opt/rocm/.gfx803-line`.

## Tested

On a Radeon RX 470 4 GB (Linux 7.0, Ubuntu 26.04, the three settings above), 2026-12-09, with both images built by
`build.sh` (`current` from a fresh clone of this branch: 37 minutes with Docker's cache warm). `next` was built again
with `gfx8-coherent-vram-aperture` (patches `ae5713e`) and rechecked: every row of its column holds on that image.

| Check | `next`: ROCm 10.2, vLLM 0.35 | `current`: ROCm 10.1, vLLM 0.29 |
|---|---|---|
| Matrix products and common operations against the CPU (fp32, fp16, every transpose, `addmm`, `bmm`, int8, softmax, layer norm, attention) | 173 checks, 0 wrong | 172 checks, 0 wrong (without `torch.topk`, below) |
| Copies from the card into pinned and registered system memory | 864 copies, 0 wrong | 864 copies, 0 wrong |
| vLLM's decode attention against PyTorch, by query heads per key-value head | right at 1, 2, 4, 5, 7, 8 and 16 | right at 2, 4, 8 and 16 |
| `torch.topk` | right | **faults the card and never returns** |
| Beside an RTX 3080 with VRAMShare's NCCL bridge: PyTorch's distributed operations | 471 checks, 0 wrong | 471 checks, 0 wrong |
| The same pair: DDP training | runs, 117-126 ms a step | runs, 117-126 ms a step; parameters within 7.5e-9 of the RTX 3080's |
| vLLM on the card alone | 0.35: Qwen3-0.6B fp16 at 67 tokens per second, 102 with graphs | **0.29 does not run**: it loads the model, passes its warm-up, then hangs at its first sampled token, on `torch.topk` |
| vLLM beside an RTX 3080 | Qwen3-0.6B tensor and pipeline parallel; Yi-1.5-6B (too big for vLLM on the RTX 3080) at 37-40 tokens per second, with the RTX 3080's own tokens | not run (the same hang) |
| The RTX 3080 writing into the card's VRAM while the card's kernels read it (VRAMShare's NCCL bridge with `XCCL_TRANSPORT=vram2`; needs `gfx8-coherent-vram-aperture`) | works: the bridge's suite 1,106 checks, 0 wrong; PyTorch's 471 operations; DDP within 7.5e-9; Yi-1.5-6B split across both cards with the RTX 3080's own tokens. Without the patch the bridge's start-up check refuses this lane. vLLM on the card alone as fast as before the patch (66.0 against 66.2 tokens per second, three runs each) | not built with the patch |

<a id="where-current-stops"></a>
### Where `current` stops

ROCm 10.1's compiler does not finish PyTorch's top-k kernel (`TensorTopK.hip`) for gfx803 above `-O0`: at `-O1` it
grew past 19.5 GB of memory in 17 minutes. So `current` builds that one kernel at `-O0`. It compiles, but on the card
it faults (three memory faults at page 0) and the call never returns. Everything that calls `torch.topk` stops
there: vLLM's sampling, top-k sampling, mixture-of-experts routing. ROCm 10.2's compiler builds the same kernel at
`-O3` in five minutes, and it is right; that is why `next` exists. Not tried: changing the kernel so ROCm 10.1's
compiler finishes it, or another top-k path for gfx803.

Not tested on either line: the RX 480, 570, 580 and 590 (the same gfx803 chip family), training beyond small jobs,
convolution models (the image has no MIOpen for gfx803).
