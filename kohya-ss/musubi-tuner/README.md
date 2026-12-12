# musubi-tuner patches

**What you get:** you can train a LoRA for a large image or video model on a card too small for it, while a second
graphics card holds the part of the model that does not fit. That card can be another NVIDIA card or a spare AMD
Radeon. It replaces the system RAM musubi-tuner normally uses for this.
- In a machine with 8 GB of RAM, an RTX 3060 trains a Wan 14B LoRA with a spare Radeon RX 6800 XT holding the model.
  musubi-tuner as released cannot even load the model there.
- With RAM to spare, a second NVIDIA card is as fast as musubi-tuner's fastest RAM mode, and the training needs 4 GB of
  RAM instead of 20.

**For:** [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) LoRA training (LoRA, LoHa, LoKr) with block swap
(`--blocks_to_swap`), on an NVIDIA card. You also need a second NVIDIA card or an AMD Radeon card with memory to spare.

**Needs:**
- musubi-tuner installed as a git checkout.
- For an AMD card: [VRAMShare](https://github.com/Cinderella-Man/vramshare)'s AMD module and park tool
  ([docs/amd.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md#park-a-models-weights-on-the-amd-card)).
- Two NVIDIA cards work with any driver. They are fast when they can copy straight from card to card: with CUDA P2P,
  or with [VRAMShare's CUDA layer](https://github.com/Cinderella-Man/vramshare/blob/main/docs/cuda-layer.md) for cards
  CUDA will not pair.

**Tested on:** musubi-tuner `f8a1b03` ([BASE](BASE)), its newest commit on `main` on 2026-12-12.

| Patch | What it does for you | Status |
|---|---|---|
| `0001-Block-swap-keep-the-swapped-blocks-on-another-graphi...` | `--block_swap_holder cuda:1` or `amd`: the swapped blocks live on that card instead of in RAM, and the model loads without passing through RAM. `--block_swap_holder_ram_blocks` keeps some of them in RAM as well | experimental |

## Measured

The model is Wan 2.1 T2V 14B (fp8, 14.3 GB). Each run trains a rank-32 LoRA on 480x272 images, with gradient
checkpointing. Times are seconds per training step, from step 10 to step 30.

### RTX 3060 12 GB + Radeon RX 6800 XT 16 GB, 8 GB of RAM

The model fits neither the 3060 nor the RAM. The 3060 sits on CPU lanes (PCIe 3.0 x4), the RX 6800 XT behind the
chipset (PCIe 3.0 x4).

| Swapped blocks kept in | Seconds per step |
|---|---|
| RAM (musubi-tuner as released, either block swap mode) | does not load |
| **the RX 6800 XT, written into the 3060 by the Radeon, 22 of 40 blocks swapped** | **4.65** |
| the RX 6800 XT, written by the Radeon, 24 of 40 swapped | 5.10 |
| an RTX 3090 on NVIDIA's stock driver (`cuda:1`) | 10.30 |
| the RX 6800 XT, read by the 3060 (`VRAMSHARE_PARK_PUSH=0`) | 17.30 |

- Each step moves the swapped blocks in twice: once forward and once backward.
- The Radeon's link behind the chipset, about 3 GB/s, sets the pace.
- The training used 3.5 GB of RAM.
- Keeping 4 blocks in pinned RAM as well gave 4.80 s, but left 189 MB of RAM free. That is not worth it on 8 GB.
- When the Radeon writes the blocks, it needs VRAMShare's `nvidia-drm` option. Without it the 3060 reads them, which
  is 3.7 times slower across a chipset.
- The RTX 3090 could not copy straight to the 3060 on the stock driver, so NVIDIA's driver staged its copies through
  RAM. With an RTX 3090 in the machine you would rather train on the 3090 itself.
- The loss after 30 steps was the same with every holder.

### Three RTX 3090s, two on PCIe 4.0 x8, one behind the chipset at x4, 121 GB of RAM

| Swapped blocks kept in (20 of 40 swapped) | Seconds per step | RAM used |
|---|---|---|
| RAM, musubi-tuner's default | 4.65 | 14.7 GB |
| RAM, pinned (`--use_pinned_memory_for_block_swap`) | 2.35 | 21.4 GB |
| RAM, `--block_swap_h2d_only` | 2.50 | 16.8 GB |
| RAM, `--block_swap_h2d_only` + pinned | 1.50 | 19.8 GB |
| **the second RTX 3090 (`--block_swap_h2d_only --block_swap_holder cuda:1`)** | **1.50** | **4.0 GB** |
| the same, RAM limited to 8 GB | 1.55 | 4.0 GB |
| RAM limited to 8 GB, musubi-tuner's own modes | does not load | |
| the RTX 3090 behind the chipset | 2.15 | 4.0 GB |
| the same, with 12 of the 20 blocks in pinned RAM (`--block_swap_holder_ram_blocks 12`) | 1.50 | 10.0 GB |
| no block swap (needs 18.7 GB on the card) | 1.35 | 3.9 GB |

- The second card holds the blocks at the same 1.50 s through VRAMShare's CUDA layer too. That was measured on the
  P2P driver, with the layer carrying every copy.
- The step takes 1.50 s against 1.35 s without block swap. The copies during the forward pass fill the card's x8
  link, and pinned RAM hits the same limit.
- On these cards a second card replaces 16 GB of RAM. It does not make the training faster than RAM can.

## Use it

```bash
cd musubi-tuner
git am /path/to/patches/kohya-ss/musubi-tuner/patches/*.patch
```

Expected: `git log --oneline -1` shows `Block swap: keep the swapped blocks on another graphics card`. A training run
with `--block_swap_holder` prints `LoRAStreamOffloader[...]: H2D-only block swap. ... masters on cuda:1.` (or `masters
on AMD Radeon ..., pushed by it.`). Nothing changes until you set the option.

| Setting | What it does |
|---|---|
| `--block_swap_holder cuda:1` | with `--blocks_to_swap N --block_swap_h2d_only --gradient_checkpointing`: the swapped blocks live on CUDA device 1. Put the training card first in `CUDA_VISIBLE_DEVICES` |
| `--block_swap_holder amd` | the swapped blocks live on the first AMD card (`amd:1` the second). Needs VRAMShare's park tool on `PYTHONPATH` and `amdgpu_nv_peer` loaded |
| `VRAMSHARE_PARK_PUSH=0` | the NVIDIA card reads the blocks instead of the AMD card writing them (slower across a chipset) |
| `--block_swap_holder_ram_blocks K` | K of the swapped blocks stay in pinned RAM and are copied at the same time as the holder's. Use it with `--block_swap_ring_size 3`, for a holder on a slower link than RAM |

The 3060 + RX 6800 XT run above, with musubi-tuner's [Wan](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/wan.md)
latents and text encoder outputs cached first:

```bash
PYTHONPATH=~/vramshare/tools/amd/park CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  python src/musubi_tuner/wan_train_network.py --task t2v-14B \
  --dit wan2.1_t2v_14B_fp8_e4m3fn.safetensors --fp8_base --dataset_config dataset.toml --sdpa \
  --mixed_precision bf16 --gradient_checkpointing --optimizer_type adamw --learning_rate 2e-4 \
  --network_module networks.lora_wan --network_dim 32 --timestep_sampling shift --discrete_flow_shift 3.0 \
  --blocks_to_swap 22 --block_swap_h2d_only --block_swap_holder amd \
  --max_train_epochs 16 --output_dir out --output_name my-lora
```

With two NVIDIA cards: `CUDA_VISIBLE_DEVICES=0,1` and `--block_swap_holder cuda:1`, the training card first.

To undo: `git reset --hard f8a1b03`. That drops the patch together with any other commit of yours in that folder.

**Not tested:**
- Models other than Wan 2.1 14B. Wan 2.2, HunyuanVideo, FramePack, FLUX.1 Kontext, FLUX.2, Qwen-Image and Z-Image
  training share this block swap, so the option reaches them, untested.
- Video datasets.
- Inference scripts: they use musubi-tuner's classic block swap.
- Full fine-tuning: a holder keeps read-only copies, so it needs frozen weights.
- Windows.
- Cards other than the RTX 3090, RTX 3060 and RX 6800 XT.
