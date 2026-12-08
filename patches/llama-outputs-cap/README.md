# llama-outputs-cap: room for more layers or bigger prompt batches (experimental)

**What you get:** for every prompt batch, llama.cpp sets aside room for one row of results (logits) per token. That
room sits on the card that holds the model's output layer. With today's large vocabularies it takes gigabytes: 2 GB at
2,048-token batches for Qwen3.8 (248K tokens). A chat reads only one row per answer. With `LLAMA_N_OUTPUTS_MAX=64` the
room shrinks to 64 rows, and the freed memory holds more layers or bigger batches. RTX 3080 alone, with the rest of
Qwen3.8-27B in system RAM: prompts 625 → 882 tokens per second, generation 6.6 → 7.9.

**For:** a model that doesn't fit your card (the rest in system RAM, or on a second card), with big prompt batches
(`-ub 2048` or more). Use it with `llama-server`, `llama-cli` and `llama-bench`. It does not work with
`llama-perplexity`, which needs every row; with the cap set, `llama-perplexity` stops with a message. Any backend.

**Needs:** nothing else. Nothing changes until you set `LLAMA_N_OUTPUTS_MAX`.

## Measured

Qwen3.8-27B UD-IQ4_XS (13.4 GiB), Ryzen 9 3900X with 8 GB of DDR4, `llama-bench`, 4,096-token prompts, tokens/s:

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
| `llama-server -c 32768 -np 1`, a 3,301-token prompt, `-ub 2048` | 704-719 | 21.4-22.1 |
| `llama-server -c 16384 -np 1`, `LLAMA_N_OUTPUTS_MAX=64 -b 4096 -ub 4096` | 930-953 | 21.7-22.1 |

With a 32K context the RTX 3080 had no room left for batches above 2,048 tokens, with or without the cap.

## Use it

```bash
LLAMA_N_OUTPUTS_MAX=64 build/bin/llama-server -m model.gguf -ngl 99 -b 4096 -ub 4096 -c 16384 -np 1
```

Expected in the log: `LLAMA_N_OUTPUTS_MAX: at most 64 outputs per batch`. The number must be at least the server's
parallel slots (`-np`); 64 leaves room for speculative decoding. Then raise `-ngl` or `-ub` until the card is full.

One catch: CUDA's scratch memory for big batches is not part of llama.cpp's plan. A batch size that loads can still
stop on the first long prompt with `CUDA error: out of memory` (in `ggml_cuda_pool`). If that happens, use a smaller
`-ub` or one layer fewer.

## What it changes

`src/llama-context.cpp`: the cap read at context creation (never below the number of sequences; ignored for
embeddings and encoder models), and a message instead of an assert when a batch asks for more rows than the cap. One
commit.
