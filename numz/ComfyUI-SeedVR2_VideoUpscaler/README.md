# SeedVR2 patches

**What you get:** SeedVR2's BlockSwap, which keeps the model's blocks off your graphics card when the model does not
fit it, runs much faster. With the blocks in system RAM, upscaling took half the time (720p: 16.7 → 8.9 s); with the
blocks on a second graphics card, 18-21 % less. Every output video is the same, bit for bit.

**For:** [SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) with BlockSwap on (`blocks_to_swap` above
0, an offload device set), in ComfyUI or from its command line, on NVIDIA cards.

**Needs:** `git` and SeedVR2 installed as a git checkout (ComfyUI's `custom_nodes/seedvr2_videoupscaler`).

**Tested on:** SeedVR2 `f736211` ([BASE](BASE)), its newest commit on 2026-12-11.

| Patch | What it does for you | Status |
|---|---|---|
| `0001-BlockSwap-copy-the-next-block-in-...` | BlockSwap copies the next block onto the card while the current one computes, and no longer copies each block back afterwards (the weights never change) | stable |

## Measured

SeedVR2's 7B model (fp16, 15.6 GB) with all 36 blocks swapped, upscaling a 480x272 clip with SeedVR2's command line,
33 frames per batch. Three RTX 3090s, each on PCIe 4.0 x8, 121 GB of RAM. Seconds for the upscaling phase, the one
BlockSwap works in, without → with the patch:

| Blocks kept in | 720p | 1080p (tiled VAE) | 720p, 99 frames |
|---|---|---|---|
| system RAM | 16.7 → **8.9** | 25.5 → **17.8** | 50.6 → **26.2** |
| a second RTX 3090, with CUDA P2P | 13.1 → **10.8** | 22.2 → **20.0** | 32.4 → **25.6** |
| a second RTX 3090, NVIDIA's stock driver with [VRAMShare's CUDA layer](https://github.com/Cinderella-Man/vramshare/blob/main/docs/cuda-layer.md) | 13.4 → 12.4 | 22.5 → 21.1 | 33.4 → 29.6 |
| the same with `PYTORCH_CUDA_ALLOC_CONF=backend:native` | **10.8** | **19.9** | **25.5** |

- The whole clip finished sooner too: 720p from RAM in 40 s instead of 49, 99 frames in 107 s instead of 132.
- **System RAM is now as good as a second card** when the machine has RAM to spare: faster for one batch (the second
  card first has to receive the whole model), the second card about 15 % faster for each further batch.
- On an RTX 3060 12 GB with only 8 GB of RAM, the patched BlockSwap ran the 7B model with its blocks read straight
  from the NVMe (memory-mapped, `--dit_offload_device cpu`): 27 s of upscaling at 720p, VAE in 512 px tiles. That
  machine needed `sudo sysctl vm.overcommit_memory=1` to map the 16.5 GB model file at all, patched or not. Unpatched,
  BlockSwap copies every block back into RAM after it runs (not tried on 8 GB).
- Encoding and decoding the frames do not change.

How a block moves now: its tensors stay on the offload device; a copy is made on the graphics card on a separate
CUDA stream while the previous block computes; after the block has run, that copy is dropped. At most three blocks
are on the card at once (the one computing, the next, and one finishing).

## Use it

```bash
cd ComfyUI/custom_nodes/seedvr2_videoupscaler
git am /path/to/patches/numz/ComfyUI-SeedVR2_VideoUpscaler/patches/0001-*.patch
```

Expected: `git log -1` shows `BlockSwap: copy the next block in during the current one, and drop the copy back`, and
SeedVR2's log shows `BlockSwap prefetch: 36 blocks, next block copied during the current one, no copy back` when it
starts upscaling. Nothing else changes: use BlockSwap as before.

Settings (environment variables):

| Setting | What it does |
|---|---|
| `SEEDVR2_BLOCKSWAP_PIN=1` | page-locks the blocks kept in RAM, so those copies run beside the computation too: about 6 s once, then about 1.5 s less per batch. For long videos with RAM to spare |
| `SEEDVR2_BLOCKSWAP_PREFETCH=0` | BlockSwap as it was |

To undo: `git revert --no-edit HEAD` in the same folder while the patch is the last commit, or reinstall the node.

**Not tested:** ComfyUI's own interface (the command line runs the same code); SeedVR2's 3B model; GGUF models;
`swap_io_components`; cards other than RTX 3090 and RTX 3060.
