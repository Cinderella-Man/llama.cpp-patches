# sched-offload-peer: a small second card's share of each prompt runs on the fast card (experimental)

**What you get:** with layer split and a small, slow second card, prompts get much faster: llama.cpp copies that
card's layers to the fast card for each large batch. RTX 3080 + Radeon RX 470: prompts 118 → 309 tokens per second;
generation 6 % slower (21.3 → 20.0).

**For:** layer split (the default `-sm layer`) across a fast card and a slow one that holds the layers that do not fit
the fast card. Any backend.

**Needs:** nothing else. Off until you set `GGML_SCHED_OFFLOAD_PEER=1`.

llama.cpp already does this for layers in system RAM ("op offload"). The patch treats a lower-priority card's layers
the same way.

## Measured

RTX 3080 12 GB + Radeon RX 470 4 GB, Vulkan, Qwen3.8-27B UD-Q3_K_XL (12.2 GiB), `-dev Vulkan1,Vulkan0 -ts 10,3
-b 2048 -ub 2048`:

| tokens/s | pp2048 | tg128 |
|---|---|---|
| without | 118 | 21.3 |
| **`GGML_SCHED_OFFLOAD_PEER=1`** | **309** | 20.0 |

Perplexity the same within the error (6.1099 against 6.1029, 24 x 512 tokens).

## Use it

```bash
GGML_SCHED_OFFLOAD_PEER=1 build/bin/llama-server -m model.gguf -ngl 99 -dev Vulkan1,Vulkan0 -ts 10,3 -ub 2048
```

`-dev` names the fast card first.

## Limits

- Experimental: one pair, one model.
- With a 32K context (`-c 32768`) llama.cpp planned a 19-25 GB buffer on the fast card and failed to allocate it. Not
  fixed: use a shorter context.
- Copies between cards go through system RAM on Vulkan, so a slow slot limits the gain.

## What it changes

`ggml-backend.cpp`: the scheduler's op offload also takes weights on a lower-priority card when the variable is set.
One commit.
