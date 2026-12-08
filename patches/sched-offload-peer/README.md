# sched-offload-peer: a second card for generation, without slower prompts (experimental)

**What you get:** when a model doesn't fit your main card and a second, slower card holds the rest, prompts no longer
slow down. The fast card does the prompt work for the second card's layers too, while generation keeps the second
card's speed advantage. RTX 3080 + Radeon RX 470: prompts 197 → 720 tokens per second with generation unchanged at
24.6. That beats the RTX 3080 alone at both: on its own it gets either 628 prompt / 6.6 generation or 433 / 10.9.

**For:** layer split (the default `-sm layer`) across a fast card and a slower one that holds the layers that don't
fit the fast card. Mixed vendors work (CUDA + Vulkan). Any model; measured on Qwen3.8-27B.

**Needs:** nothing else. Off until you set `GGML_SCHED_OFFLOAD_PEER=1`. Prompt batches of 2,048 tokens
(`-b 2048 -ub 2048`).

Why this helps: generation reads every weight once per token, so each card reading its own layers from its own memory
is fastest, and a spare card's memory beats system RAM by far (the RX 470 at ~211 GB/s against dual-channel DDR4's
~43). Prompts are the opposite: they're compute work, where an old card is slow. llama.cpp already moves prompt work
for layers in system RAM to the GPU ("op offload": the weights are copied over once per batch). This patch does the
same for a slower card's layers.

## Measured

RTX 3080 12 GB (PCIe 3.0 x4 chipset slot) + Radeon RX 470 4 GB, Ryzen 9 3900X, 8 GB of DDR4. Qwen3.8-27B UD-IQ4_XS
(13.4 GiB, more than the RTX 3080 holds), CUDA + Vulkan, `-dev CUDA0,Vulkan0 -ts 4,1`, `llama-bench`, tokens/s:

| | prompt, 2,048-token batches | prompt, 512-token batches | generation |
|---|---|---|---|
| RTX 3080 alone, 55 layers (the rest on the CPU), set up for generation | out of memory at this batch size | 433 | 10.9 |
| RTX 3080 alone, 44 layers, set up for prompts | 628 | | 6.6 |
| both cards | 197 | 203 | 24.6 |
| **both cards, `GGML_SCHED_OFFLOAD_PEER=1`** | **720** | 346 | **24.2-24.6** |

After a 30,720-token conversation, a 2,048-token prompt (q8_0 context cache, flash attention):

| | prompt | generation |
|---|---|---|
| RTX 3080 alone, 50 layers, 512-token batches (after 32,512 tokens) | 319 | 4.4 |
| both cards | 106 | 17.7 |
| **both cards, with the patch** | **572** | 19.1 |

Quality: perplexity in 2,048-token chunks (79 chunks) 4.2714 with the patch, 4.2713 without (± 0.032), and the patch
computes it 2.3× faster (5.4 s a chunk against 12.5). Both cards on Vulkan (`-dev Vulkan1,Vulkan0`) with the patch:
prompts 613.

## Use it

```bash
GGML_SCHED_OFFLOAD_PEER=1 build/bin/llama-server -m model.gguf -ngl 99 \
  -dev CUDA0,Vulkan0 -ts 4,1 -b 2048 -ub 2048 -c 32768 -ctk q8_0 -ctv q8_0 -np 1
```

- `-dev` names the fast card first. `build/bin/llama-server --list-devices` shows the names on your machine.
- `-ts` splits the layers. Give the slower card what doesn't fit the fast one, and leave the fast card about 1 GB free
  for its working memory.
- `-np 1`: one chat at a time. llama-server's default of several needs more working memory than the 12 GB card had
  left (`cudaMalloc failed: out of memory` at start).
- `-b 2048 -ub 2048`: the weights are copied once per batch, so bigger batches pay most. At 512-token batches prompts
  still gain (204 → 346), but the RTX 3080 alone set up for prompts is faster there.

Checked as a reader would (fresh clones of llama.cpp master `aa16847d7` and this repository, `apply.sh`, CUDA + Vulkan
build): llama-bench 725 / 24.7; llama-server with the line above, a 2,421-token prompt at 521 tokens/s (a full batch
and a small one, which still pays the copy), generation 21.5-21.9.

## Limits

- Experimental: one machine, one model family.
- The weights of the slower card's layers are copied through system RAM for every prompt batch (about 2.7 GB per
  batch here), through two pinned buffers so the read and the write overlap. The fast card's slot sets the speed
  (here PCIe 3.0 x4); a faster slot shortens it. `GGML_SCHED_OFFLOAD_PEER_GENERIC_COPY=1` uses llama.cpp's own copy
  (slower; for comparison).
- Pipeline parallelism is off while the variable is set (prompts run on one card, so it has nothing to overlap).
- If you applied an earlier version of this patch, apply on a fresh branch (`apply.sh --branch patched ...` from
  master): the old commit has another title, so `apply.sh` can't tell it is already there.

## What it changes

`ggml-backend.cpp`: the scheduler's op offload also takes weights on a lower-priority card, for graphs whose matmuls
are large enough to offload (prompt batches). The output layer stays put, each copied input is kept once, and a write
into the slower card's own cache doesn't pull the next ops back to it. `src/llama-context.cpp`: llama.cpp doesn't pin a
layer's norms to the slower card for batches of 32+ tokens. The copy of the slower card's weights goes through two
pinned host buffers, queued on the fast card's stream. One commit.
