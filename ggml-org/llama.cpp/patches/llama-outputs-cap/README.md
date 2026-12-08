# llama-outputs-cap: llama-bench measures what llama-server can run (experimental)

**What you get:** `llama-bench` numbers that match what fits in `llama-server`. For every prompt batch, `llama-bench`
(and `llama-completion`) set aside room for one row of results (logits) per token, on the card that holds the model's
output layer. With today's large vocabularies that is gigabytes: 4 GB at 4,096-token batches for Qwen3.8 (248K
tokens). `llama-server` and `llama-cli` already set aside one row per chat. With `LLAMA_N_OUTPUTS_MAX=64` the other
tools set aside 64 rows too. It matters most when a small second card holds the output layer: with
[sched-offload-peer](../sched-offload-peer), RTX 3080 + Radeon RX 470, `llama-bench` at 4,096-token batches stops with
`radv/amdgpu: Failed to allocate a buffer` without the cap and reads prompts at 1,093 tokens per second with it.

**For:** measuring a model that doesn't fit your card (the rest in system RAM, or on a second card) with big prompt
batches (`-ub 2048` or more), or running it with `llama-completion`. You don't need it for `llama-server` or
`llama-cli`. It does not work with `llama-perplexity`, which needs every row; with the cap set, `llama-perplexity`
stops with a message. Any backend.

**Needs:** nothing else. Nothing changes until you set `LLAMA_N_OUTPUTS_MAX`.

## Measured

Qwen3.8-27B UD-IQ4_XS (13.4 GiB), Ryzen 9 3900X with 8 GB of DDR4, `llama-bench`, 4,096-token prompts, tokens/s, on
llama.cpp `5c28615b8`. (From `866dc60a3`, 2026-12-07, llama.cpp's allocator reuses that memory when the output layer is
on the big card: stock `llama-bench` then fits 52 layers at `-ub 2048` (794) and 48 at `-ub 4096` (881) without the cap.
The RX 470 case below still needs it on llama.cpp `aa16847d7`.)

| RTX 3080 12 GB alone, the rest on the CPU | layers on the card | prompt | generation |
|---|---|---|---|
| stock, `-ub 2048` (as many layers as fit) | 44 | 625 | 6.6 |
| `LLAMA_N_OUTPUTS_MAX=64`, `-ub 2048` | 52 | 789 | 9.4 |
| `LLAMA_N_OUTPUTS_MAX=64`, `-ub 4096` | 48 | 882 | 7.9 |

RTX 3080 + Radeon RX 470 4 GB with [sched-offload-peer](../sched-offload-peer) (`-ts 4/1`): the RX 470 holds the output
layer, and its compute buffer drops from 2,036 MiB to 96 MiB. That lets 4,096-token batches fit, which were out of
memory before:

| RTX 3080 + RX 470, `GGML_SCHED_OFFLOAD_PEER=1` | prompt | generation |
|---|---|---|
| `-ub 2048` | 859 | 24.6 |
| `LLAMA_N_OUTPUTS_MAX=64`, `-ub 4096` | 1,089 | 24.7 |

`llama-server` (no cap needed), a 3,366-token chat prompt: 672 at `-c 32768 -ub 2048`, 909 at
`-c 12288 -b 4096 -ub 4096`. With a 32K context the RTX 3080 had no room left for 4,096-token batches, and at 16K the
first long prompt can run out of CUDA's scratch memory.

## Use it

```bash
LLAMA_N_OUTPUTS_MAX=64 build/bin/llama-bench -m model.gguf -ngl 48 -b 4096 -ub 4096 -p 4096
```

Expected in the log with `-v`: `LLAMA_N_OUTPUTS_MAX: at most 64 outputs per batch`. Then raise `-ngl` or `-ub` until
the card is full; `llama-server` with the same `-ngl`, `-b` and `-ub` fits too.

One catch: CUDA's scratch memory for big batches is not part of llama.cpp's plan. A batch size that loads can still
stop on the first long prompt with `CUDA error: out of memory` (in `ggml_cuda_pool`). If that happens, use a smaller
`-ub` or one layer fewer.

## What it changes

`src/llama-context.cpp`: the cap read at context creation (never below the number of sequences; ignored for
embeddings and encoder models), and a message instead of an assert when a batch asks for more rows than the cap. One
commit.
