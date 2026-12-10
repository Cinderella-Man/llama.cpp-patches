# offload-peer-vramshare: the old card's weights copied by the fast card itself, through VRAMShare (experimental)

**What you get:** with [sched-offload-peer](../sched-offload-peer), the fast card does the prompt work for a slower
card's layers and copies their weights over for every prompt batch, through system RAM. With this patch and
[VRAMShare](https://github.com/Cinderella-Man/vramshare), the fast card reads those weights straight from the slower
card's memory. No CPU, no system RAM and no host thread are involved, and the copy can run on its own stream while the
fast card computes.

**For:** an NVIDIA card (CUDA) with a slower AMD card (Vulkan) holding the layers that don't fit, layer split, Linux.
Built for links faster than the test machine's: both cards behind a PCIe switch, or both on CPU lanes.

**Needs:** `sched-offload-peer` and `vulkan-allreduce-shared-vram` (`apply.sh` adds them), and VRAMShare's
`amdgpu_nv_peer` module loaded. Without it amdgpu moves an exported buffer to system RAM, and the AMD card's own
generation then reads its weights from RAM.

## Measured, honestly

RTX 3080 12 GB in a PCIe 3.0 x4 chipset slot + Radeon RX 470 4 GB, Qwen3.8-27B UD-IQ4_XS, CUDA + Vulkan
`-dev CUDA0,Vulkan0 -ts 4,1 -b 2048 -ub 2048`, `GGML_SCHED_OFFLOAD_PEER=1`, tokens/s:

| the copy of the RX 470's weights | prompt (2,048) | generation |
|---|---|---|
| through pinned system RAM (sched-offload-peer alone) | 859 | 24.6 |
| **through VRAMShare** | 865 | 24.4 |
| **through VRAMShare, overlapped with compute** | 882-888 | 24.3 |

With 3,072-token batches (`LLAMA_N_OUTPUTS_MAX=64 -b 3072 -ub 3072`, a 3,072-token prompt): 1,005 through RAM, 1,018
through VRAMShare overlapped. In llama-server (the line below, a 3,366-token chat prompt): 669 through RAM, 674
through VRAMShare overlapped; answers at 23.5-24.0 either way.

On this machine the gain is small (+1 to +3 %). The fast card's PCIe 3.0 x4 slot caps both routes near 2.9 GB/s. The
overlap can hide only the first two layers' copies behind the fast card's own layers: each later layer's copy
(~230 MB, ~80 ms) is longer than that layer's compute (~27 ms), and a bigger ring doesn't fit the 12 GB card. At
4,096-token batches the ring doesn't fit next to the bigger working memory. Where a layer's copy is
shorter than its compute (a faster link), the overlap hides nearly all of it. That case is not measured yet. Perplexity
was identical in every arm.

With a fast second card the switch costs prompt speed either way, less through VRAMShare: RTX 3080 + Radeon RX
6800 XT (llama.cpp `64aa64d1d`, the same model, `-ts 4,1`, 2,048-token batches), prompts 1,096 tokens per second without
`GGML_SCHED_OFFLOAD_PEER`, 827 with it through pinned RAM, 955 through VRAMShare overlapped (3.2 GB of the RX 6800 XT
mapped); generation 39.7 / 39.8 / 39.0; perplexity the same in all three (4.4296 / 4.4302 / 4.4302).

## Use it

```bash
sudo insmod amdgpu_nv_peer.ko          # from VRAMShare, once per boot
GGML_SCHED_OFFLOAD_PEER=1 GGML_VK_EXPORT_BUFFERS=1 GGML_SCHED_OFFLOAD_PEER_VRAMSHARE=1 GGML_SCHED_OFFLOAD_PEER_OVERLAP=1 \
  build/bin/llama-server -m model.gguf -ngl 99 -dev CUDA0,Vulkan0 -ts 4,1 -b 2048 -ub 2048 \
  -c 32768 -ctk q8_0 -ctv q8_0 -np 1
```

- `GGML_VK_EXPORT_BUFFERS=1`: the Vulkan device allocates its buffers as dma-bufs, so the NVIDIA card can map them.
- `GGML_SCHED_OFFLOAD_PEER_VRAMSHARE=1`: the copy through the mapping (falls back to the pinned copy when the mapping
  fails).
- `GGML_SCHED_OFFLOAD_PEER_OVERLAP=1`: the copies on a second stream, two layers ahead.
- `GGML_SCHED_PEER_DEBUG=1`: says why the overlap stays off when it does.

Expected in the log with `-v`: `CUDA0 maps ... MiB of Vulkan0 through VRAMShare`, and with the overlap
`overlap ring 2 x ... MiB on CUDA0, ... groups`.

## What it changes

- `ggml-vulkan`: buffers allocated as exportable dma-bufs when asked; a proc address that hands out the fd.
- `ggml-cuda`: maps a dma-buf on a CUDA device (the device's `nvidia-drm` imports it, the memory object goes into a
  `/dev/nvidiactl` fd, CUDA imports that); device-to-device copies; a second stream with events.
- `ggml-backend`: the offload's copy through the mapping; the overlap (weights grouped by layer, copied into a two-slot
  ring on the side stream, the compute stream waiting only for its group).

One commit.
