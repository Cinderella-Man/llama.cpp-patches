# vLLM for an AMD card that AMD's vLLM image leaves out (Radeon RX 6800, 6800 XT, 6900 XT)

- **What you get:** a Docker image in which vLLM 0.35 runs on a Radeon RX 6800, 6800 XT or 6900 XT (`gfx1030`):
  alone, or beside an NVIDIA card with VRAMShare's NCCL bridge, tensor and pipeline parallel. AMD's own vLLM image
  has no vLLM kernels for this chip and no PyTorch kernels for it either.
- **Who it is for:** you have one of these cards and want vLLM on it. Turn on PyTorch's TunableOp ([below](#run-it-fast));
  with it vLLM generated about as fast as llama.cpp on these cards, without it about a third as fast.
- **What you need first:** Docker, `git`, `curl`, `patch`, and a machine to compile on (no GPU needed; the machine
  with the card works too). AMD's vLLM image is about 23 GB to download and 67 GB unpacked. After the downloads the
  build takes a few minutes (vLLM's compile: 2.5 minutes with 16 jobs on a 24-thread machine).

## Build

```bash
git clone https://github.com/Cinderella-Man/patches.git
patches/tools/vllm-rocm-build/build.sh gfx1030
```

Expected, at the end: `built: vllm-rocm/vllm:0.35-gfx1030 (<image id>)`.

What it does:

1. Downloads AMD's three PyTorch kernel packages for the chip (`amd_torch_device_gfx1030`, `rocm_sdk_device_gfx1030`,
   `amd_torchvision_device_gfx1030`, about 535 MB) from AMD's index `https://stable.repo.amd.com/rocm/whl-next`.
   Without them every GPU call in AMD's vLLM image fails with `invalid kernel file` on this card.
2. Takes vLLM's `v0.35.0` and applies three patches of this repository: `vllm-project/vllm/next/patches/0002-...`
   (pipeline parallel with one engine per card), `0003-...` (the warm-up without torchvision) and
   `vllm-project/vllm/next/other-chips/0001-...` (tensor parallel beside an NVIDIA card). Their reasons are in
   [vllm-project/vllm](../../vllm-project/vllm/README.md).
3. Builds vLLM for the chip inside AMD's image `rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`,
   with three Python packages vLLM 0.35 needs newer than the image has (`compressed-tensors` 0.20.1, `xgrammar`
   0.2.9, `orjson` 3.13.0).

Settings (environment): `VLLM_ROCM_BUILD` the work folder (default `~/vllm-rocm-build`); `MAX_JOBS` compile jobs;
`VLLM_SRC` an existing vLLM clone with the `v0.35.0` tag; `DRY=1` prepares and patches, then stops;
`NETWORK=none` builds with no network once `<work>/ctx/extra/` holds the three Python packages and
`<work>/ctx/triton_kernels/` the Triton kernels vLLM's build would fetch.

Another chip: `build.sh gfx1100` and so on takes that chip's packages, if AMD publishes them under the same names;
only `gfx1030` was tested.

## Check it on the card

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video vllm-rocm/vllm:0.35-gfx1030 \
  python3 -c 'import torch, vllm; print(vllm.__version__, torch.cuda.get_device_name(0), torch.ones(2, device="cuda") + 1)'
```

Expected: `0.35.0+gfx1030 AMD Radeon RX 6800 XT tensor([2., 2.], device='cuda:0')`, with your card's name.

Beside an NVIDIA card, VRAMShare's `run-pair.sh` and `run-group.sh` set `VLLM_ROCM_ALL_GATHER_PYNCCL=1`, which the
third patch reads. Started another way, set it on both sides, or tensor parallel stops at the first logits.

## Run it fast

Without help, vLLM's matrix multiplies on this chip run rocBLAS kernels made for big matrices: one generated token's
weights are read at about 120 GB/s of the card's 512. PyTorch's TunableOp times the available kernels for each shape
and keeps the fastest. Turn it on with a file in a folder you keep (mount it into the container):

```bash
-e PYTORCH_TUNABLEOP_ENABLED=1 -e PYTORCH_TUNABLEOP_TUNING=1 -e PYTORCH_TUNABLEOP_FILENAME=/keep/tunableop.csv
```

The first run with a new model tunes: its first prompt took a minute here. Later runs read the file (PyTorch adds the
card's number to its name: `tunableop0.csv`). VRAMShare's `run-pair.sh` and `run-group.sh` do this with
`AMD_TUNABLEOP=1`. Lines like `rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1030.dat` while it tunes are
harmless: hipBLASLt has no kernels for this chip.

## Tested

An RTX 3080 12 GB (vLLM 0.35.0 for CUDA) and a Radeon RX 6800 XT 16 GB in one machine, 2026-12-10, fp16, eager,
through VRAMShare's NCCL bridge. Every run gave the same tokens on both cards as the RX 6800 XT alone. Tokens per
second while generating:

| | Qwen3-0.6B | Yi-1.5-6B (12 GB) | Yi-1.5-6B, TunableOp on the AMD side |
|---|---|---|---|
| RX 6800 XT alone | 56 | 11 | **30** |
| Tensor parallel across both | 48 | 29 | **49** |
| Pipeline parallel across both | 49-50 | 16 | **40** |

llama.cpp on the same cards: Yi-1.5-6B at 35 tokens per second on the RX 6800 XT alone, 46-50 across both.

The image those runs used was built from the same inputs in steps by hand. This script was then checked by a build
without network from copies of the same downloads, and the vLLM it built ran tensor parallel across both cards.

If pip calls a copied wheel invalid during the build (seen with Docker's older builder, without BuildKit), install the
wheels from a mounted folder instead: `docker run -v <folder>:/w ...` with `pip install --no-index --no-deps /w/*.whl`,
then `docker commit`.
