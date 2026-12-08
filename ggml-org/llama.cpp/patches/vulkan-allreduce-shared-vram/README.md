# vulkan-allreduce-shared-vram: tensor parallel on Vulkan without the trip through system RAM

**What you get:** with `-sm tensor` on Vulkan, the cards add up their results in each other's video memory instead of
in system RAM. On a Tesla V100 + RTX 3090, prompts got 18 % faster. On an RTX 3080 + Radeon RX 470, generation after
a 32,000-token prompt stayed at 22 tokens per second instead of falling to 7.

**For:** two or more cards in one model with `-sm tensor` on Vulkan, which CUDA cannot pair: different generations,
or an NVIDIA card with an AMD card.

**Needs:** the cards must be able to read each other's video memory. On NVIDIA that takes VRAMShare's `nvidia-drm`
option, and with an AMD card its `amdgpu_nv_peer` module:
[VRAMShare](https://github.com/Cinderella-Man/vramshare) has the steps. Check:
`cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints `Y`. Without it the patch says so and adds up
through system RAM as usual.

## Measured

Tesla V100 (PCIe 3.0 x4) + RTX 3090 (PCIe 4.0 x16), driver 580.178.04, Qwen3.8-27B Q8_0, `-sm tensor`:

| tokens/s | prompt (2048) | generation |
|---|---|---|
| through system RAM (stock) | 347 | 27.9 |
| **through the shared memory** | **412** | **28.9** |

RTX 3080 12 GB + Radeon RX 470 4 GB, Qwen3.8-27B UD-IQ4_XS (13.4 GiB, more than the RTX 3080 holds), `-sm tensor
-ts 10,3`, q8_0 context cache, prompt / generation in tokens/s:

| | short | after 16,384 tokens | after 32,512 tokens |
|---|---|---|---|
| through system RAM (stock) | 180 / 24.8 | 155 / 7.4 | 146 / 7.4 |
| **through the shared memory** | 177 / 24.8 | 146 / **22.6** | 137 / **21.8** |

Perplexity was identical to the stock path on both pairs.

On llama.cpp `5c28615b8` with this collection applied (RTX 3080 + RX 470, Qwen3.8-27B UD-IQ3_XXS, `-ts 10/3`),
generation after an 8,192-token prompt: 7.4 tokens/s through system RAM, **24.2** through the shared memory.

## Use it

```bash
GGML_VK_ALLREDUCE_P2P=1 build/bin/llama-server -m model.gguf -ngl 99 -sm tensor -dev Vulkan1,Vulkan0 -ts 10,3
```

`-dev` lists the faster card first; `build/bin/llama-bench --list-devices` shows the names on your machine. `-ts` sets
each card's share: give the card with less memory less.

## Check it

Expected in the log: `ggml_vulkan: all-reduce writes straight into peer VRAM (dma-buf P2P)`. Other lines:

- `P2P all-reduce needs nvidia-drm with peer_vidmem_dmabuf=1 (VRAMShare), using host memory`: VRAMShare's
  `nvidia-drm` is not loaded (a reboot brings NVIDIA's own back unless VRAMShare's boot install is in place).
- `P2P all-reduce buffers failed, using host memory` or `peer dma-buf not importable`: the cards cannot read each
  other's memory yet; check the driver steps.

`GGML_VK_ALLREDUCE_P2P=force` skips the `nvidia-drm` check (for a driver that shares video memory some other way).
Without VRAMShare's `nvidia-drm`, an AMD card then stops at the first token: `radv/amdgpu: Not enough memory for
command submission.`, then `device lost on Vulkan0`.

## Limits

- Two pairs tested. Prompts gain little or lose on the AMD pair; the gain is generation after long prompts.
- On CUDA-capable pairs, CUDA with NCCL is faster than any Vulkan path.

## What it changes

Each card's receive buffer lives in its own video memory, is shared as a dma-buf, and the other cards write straight
into it. The buffers are rounded up to 64 KiB, the size NVIDIA's driver needs to import memory from an AMD card. When an
NVIDIA card takes part, it first checks that VRAMShare's `nvidia-drm` option is on. Three commits; builds on
llama.cpp's Vulkan all-reduce.
