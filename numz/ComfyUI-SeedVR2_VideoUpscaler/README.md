# SeedVR2 patches

**What you get:** SeedVR2 upscales video faster when its model does not fit your graphics card, and when you have more
than one card. With the model's blocks kept on a second RTX 3090 and the VAE's tiles shared with the other cards, a
720p clip took 31 s instead of 44, a 1080p clip 61 s instead of 95. An RTX 3060 12 GB with 8 GB of RAM runs
SeedVR2's 7B model at the card's own speed, with the weights streamed from the NVMe or held by a spare AMD card. Every
output is the same, bit for bit, as SeedVR2's own with the same settings.

**For:** [SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) with BlockSwap on (`blocks_to_swap` above
0, an offload device set), in ComfyUI or from its command line, on NVIDIA cards. Patch 0004 helps only with a second
NVIDIA card; patch 0003 needs an AMD card and [VRAMShare](https://github.com/Cinderella-Man/vramshare).

**Needs:** `git` and SeedVR2 installed as a git checkout (ComfyUI's `custom_nodes/seedvr2_videoupscaler`).

**Tested on:** SeedVR2 `f736211` ([BASE](BASE)), its newest commit on 2026-12-11.

| Patch | What it does for you | Status |
|---|---|---|
| `0001-BlockSwap-copy-the-next-block-in-...` | BlockSwap copies the next block onto the card while the current one computes, and no longer copies each block back afterwards (the weights never change) | stable |
| `0002-Load-the-DiT-in-the-background-...` | the model is loaded onto its offload device (RAM or another card) while the VAE encodes the frames, so the upscaling no longer starts with a wait | stable |
| `0003-BlockSwap-park-the-swapped-blocks-on-an-AMD-card-...` | the model's blocks can live on a spare AMD card instead of in RAM (`SEEDVR2_BLOCKSWAP_PARK=amd`) | experimental |
| `0004-VAE-share-the-tiles-...` | tiled encoding and decoding share their tiles with other NVIDIA cards (`SEEDVR2_VAE_HELPERS`, `SEEDVR2_VAE_ENCODE_HELPERS`) | experimental |

## Measured

SeedVR2's 7B model (fp16, 15.6 GB) with all 36 blocks swapped, upscaling a 480x272 clip with SeedVR2's command line,
33 frames per batch. Seconds.

### Three RTX 3090s, two on PCIe 4.0 x8, one behind the chipset at x4, 121 GB of RAM (0001, 0002, 0004)

The upscaling phase, the one BlockSwap works in:

| Blocks kept in | 720p: as released → 0001 → + 0002 | 1080p (tiled VAE) → 0001 | 720p, 99 frames → 0001 → + 0002 |
|---|---|---|---|
| system RAM | 16.7 → 8.3 → 8.4 | 25.5 → 17.2 | 50.6 → 24.4 → 24.9 (22.1 with `SEEDVR2_BLOCKSWAP_PIN=1`) |
| a second RTX 3090, with CUDA P2P | 13.1 → 10.8 → **7.5** | 22.2 → 20.0 | 32.4 → 25.5 → **22.3** |
| a second RTX 3090, NVIDIA's stock driver with [VRAMShare's CUDA layer](https://github.com/Cinderella-Man/vramshare/blob/main/docs/cuda-layer.md) | 13.4 → 12.4 | 22.5 → 21.1 | 33.4 → 29.6 |
| the same with `PYTORCH_CUDA_ALLOC_CONF=backend:native` | 10.8 → **7.4** | 19.9 | 25.5 |

The VAE with 0004, its tiles shared with the other two cards (encoding on the card that does not hold the model,
decoding on the card that held it), each against the same tiles on one card:

| | encode | decode | whole run |
|---|---|---|---|
| 720p, 768 px tiles: one card → shared | 7.9 → **4.9** | 18.7 → **11.7** | 41 → **31** |
| 1080p, SeedVR2's default 1024 px tiles: one card → shared | 19.4 → **10.4** | 46.3 → **25.3** | 91 → **61** |
| 720p, 99 frames, 768 px tiles: one card → shared | 22.9 → **14.7** | 55.7 → **34.2** | 110 → **80** |

- From SeedVR2 as released to all four patches, the second card holding the blocks: 720p 44 → 31 s, 1080p 95 → 61 s,
  99 frames 113 → 80 s.
- With 0001, system RAM is about as good as a second card on a machine with RAM to spare; with 0002 the second card
  is ahead again for one batch (7.5 against 8.4 s), and pinned RAM catches up on long clips.
- One card's VAE did not get faster: cuDNN's algorithm search, larger split limits and `--compile_vae` were slower or
  ran out of memory; other tile sizes changed little.
- 0004 also works with [VRAMShare's CUDA layer](https://github.com/Cinderella-Man/vramshare/blob/main/docs/cuda-layer.md)
  carrying every copy between the three cards instead of CUDA P2P: the same times (720p 41 → 31 s, 1080p 91 → 61 s)
  and the same video, bit for bit.
- Single images (one frame per batch) depend on where the blocks are kept, because the copies take longer than the
  computation. Seconds per image: pinned RAM (`SEEDVR2_BLOCKSWAP_PIN=1`) 1.26, a second RTX 3090 1.29 (the same
  through VRAMShare's CUDA layer), the RTX 3090 behind the chipset 2.53, ordinary RAM 2.83, a PCIe 4.0 NVMe 7.35
  (behind disk encryption, which held its reads to 1.8 GB/s). In batches of 5 frames the second card is ahead of
  pinned RAM: 1.94 against 2.39 s per pass.

### RTX 3060 12 GB + Radeon RX 6800 XT 16 GB, 8 GB of RAM (0001-0003)

The model fits neither the 3060 nor the RAM. The RX 6800 XT sits behind the chipset (PCIe 3.0 x4), the 3060 on CPU
lanes (PCIe 3.0 x4). VAE in 512 px tiles (1024 px decoding runs a 12 GB card out of memory at 720p).

| Blocks kept in (720p, 33 frames) | upscaling | whole run |
|---|---|---|
| **the RX 6800 XT, 0003, pushed by it** | **19.3** | **103** |
| **the NVMe, memory-mapped (`--dit_offload_device cpu`, 0001)**: a PCIe 4.0 Samsung 980 PRO | **20.0** | **102** |
| an RTX 3090 on NVIDIA's stock driver | 29.2 | 112 |
| the RX 6800 XT, 0003, read by the 3060 | 33.8 | 118 |
| 99 frames: RX pushed / NVMe / RTX 3090 | **57.3** / **59.4** / 87.5 | 287 / 286 / 315 |

- The 3060's own computation takes about 19 s per batch. The Radeon writing the blocks and the NVMe read through
  0001's pinned buffers both deliver them in time: a tie. The RTX 3090 (its copies staged through RAM by NVIDIA's
  driver) and the 3060 reading the Radeon across the chipset keep it waiting. With an RTX 3090 you would rather run
  SeedVR2 on the 3090 itself.
- Pushed means the AMD card's own copy queue writes each block into the 3060 (2.98 GiB/s), which needs VRAMShare's
  `nvidia-drm` option; without it the 3060 reads the AMD card's memory, slowly across a chipset (1.04 GiB/s).
- First measured with the NVMe at 28.5 s: 0001 then issued the file's copies from the main thread, where CUDA's copy
  from pageable memory held back the computation. Fixed in 0001 before the numbers above; the drive reads the file at
  5.7 GB/s on its own.
- The model file (16.5 GB) is mapped whole: on 8 GB of RAM and 4 GB of swap Linux refuses that by default, with any
  offload device. `sudo sysctl vm.overcommit_memory=1` for the run (or more swap) lets it load.
- On 99 frames the parked runs ended with about 640 MB of RAM free, 1 GB less than with the RTX 3090 holding the
  blocks. Not explained yet.

## Use it

```bash
cd ComfyUI/custom_nodes/seedvr2_videoupscaler
git am /path/to/patches/numz/ComfyUI-SeedVR2_VideoUpscaler/patches/*.patch
```

Expected: `git log --oneline -4` shows the four patches, and SeedVR2's log shows `BlockSwap prefetch: 36 blocks, next
block copied during the current one, no copy back` and `Loading the DiT in the background while the VAE encodes`.
Nothing else changes until you set one of the variables below. 0001 alone works too; 0003 needs 0001.

| Setting | What it does |
|---|---|
| `SEEDVR2_VAE_HELPERS=cuda:1[,cuda:2]` | decoding shares its tiles with these cards (with `--vae_decode_tiled`; a card that held the blocks is fine) |
| `SEEDVR2_VAE_ENCODE_HELPERS=cuda:0` | encoding shares its tiles with these cards (with `--vae_encode_tiled`); not the card that holds the blocks: the model loads onto it while the frames are encoded |
| `SEEDVR2_BLOCKSWAP_PIN=1` | page-locks the blocks kept in RAM, so their copies run beside the computation: worth it for long videos with RAM to spare |
| `SEEDVR2_BLOCKSWAP_PARK=amd` | with `--dit_offload_device cpu`: the blocks live on the first AMD card (`amd:1` the second). Needs [VRAMShare's park tool](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md#park-a-models-weights-on-the-amd-card) on `PYTHONPATH` |
| `VRAMSHARE_PARK_PUSH=0` | parked blocks read by the NVIDIA card instead of pushed by the AMD card |
| `SEEDVR2_PRELOAD_DIT=0` | the model loads at the start of the upscaling, as before |
| `SEEDVR2_BLOCKSWAP_PREFETCH=0` | BlockSwap as it was |

The 3060 + RX 6800 XT run above:

```bash
sudo sysctl vm.overcommit_memory=1    # only with less RAM + swap than the model file
SEEDVR2_BLOCKSWAP_PARK=amd PYTHONPATH=~/vramshare/tools/amd/park CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python custom_nodes/seedvr2_videoupscaler/inference_cli.py clip.mp4 --output out.mp4 \
  --dit_model seedvr2_ema_7b_fp16.safetensors --resolution 720 --batch_size 33 \
  --cuda_device 0 --dit_offload_device cpu --blocks_to_swap 36 \
  --vae_encode_tiled --vae_decode_tiled --vae_encode_tile_size 512 --vae_decode_tile_size 512
```

To undo: `git reset --hard f736211` drops the patches together with any other commit of yours in that folder;
reinstalling the node also works.

**Not tested:** ComfyUI's own interface (the command line runs the same code); SeedVR2's 3B model; GGUF models;
`swap_io_components`; patch 0004 through VRAMShare's CUDA layer on NVIDIA's stock driver (tested with the layer forced
on the P2P driver); cards other than RTX 3090, RTX 3060 and RX 6800 XT.
