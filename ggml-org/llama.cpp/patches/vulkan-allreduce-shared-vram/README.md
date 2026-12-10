# vulkan-allreduce-shared-vram: tensor parallel on Vulkan without the trip through system RAM

**What you get:** with `-sm tensor` on Vulkan, the cards add up their results in each other's video memory instead of
in system RAM. On a Tesla V100 + RTX 3090, prompts got 18 % faster. On an RTX 3080 + Radeon RX 6800 XT, prompts got
20 % faster and generation 2-4 %, against stock with [vulkan-allreduce-host-shrink](../vulkan-allreduce-host-shrink).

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

**The RX 470 rows compare with stock's tensor split before
[vulkan-allreduce-host-shrink](../vulkan-allreduce-host-shrink).** Stock's fall to 7.4 tokens/s after a long prompt has
the shape of that bug: generation fell after the first long prompt and stayed flat. On the RX 6800 XT pair the bug
alone made the same fall (49 → 17.7), and stock with the fix generated as fast as this patch (43.6 against 43.5 after
32,512 tokens). The RX 470 pair has not been measured again with the fix, so most of its 7 → 22 is likely that bug, not
this patch.

RTX 3080 12 GB + Radeon RX 6800 XT 16 GB, Yi-1.5-6B f16, `-sm tensor -ts 1,1`, both with
vulkan-allreduce-host-shrink, `llama-server` chat requests, tokens/s:

| | short prompt: generating | 3,013-token prompt: reading / generating |
|---|---|---|
| through system RAM (stock + the fix) | 48.6-49.3 | 1,345-1,367 / 46.1-47.4 |
| **through the shared memory** | **49.7-50.4** | **1,612-1,641** / **48.2-48.3** |

Qwen3.8-27B UD-IQ4_XS on the same pair, `-ts 3,4`, 32K context, after 32,512 tokens (`llama-batched-bench`), reading /
generating: stock + vulkan-allreduce-host-shrink 411 / 28.6, through the shared memory 461 / 28.9.

On llama.cpp `5c28615b8` with this collection applied (RTX 3080 + RX 470, Qwen3.8-27B UD-IQ3_XXS, `-ts 10/3`),
generation after an 8,192-token prompt: 7.4 tokens/s through system RAM, **24.2** through the shared memory (against
stock before the fix, as above).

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

- Three pairs tested. On the RX 6800 XT pair the gain is prompts (+20 %); generation gains 2-4 %. On the RX 470 pair
  prompts gained nothing or lost a little.
- On CUDA-capable pairs, CUDA with NCCL is faster than any Vulkan path.

## What it changes

Each card's receive buffer lives in its own video memory, is shared as a dma-buf, and the other cards write straight
into it. The buffers are rounded up to 64 KiB, the size NVIDIA's driver needs to import memory from an AMD card. When an
NVIDIA card takes part, it first checks that VRAMShare's `nvidia-drm` option is on. Three commits; builds on
llama.cpp's Vulkan all-reduce.
