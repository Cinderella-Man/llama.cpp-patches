# tp-async-allreduce: two cards exchange results while they compute

**What you get:** with `-sm tensor` on two cards, prompts get faster: the cards send their results to each other
while they already work on the next part. Tesla V100 + RTX 3090: +9 %. Two RTX 3090s: +1 to +5 % with NVIDIA's NCCL,
+8 % with the VRAMShare NCCL fork. Generation does not change.

**For:** two cards, CUDA with NCCL, `-sm tensor`, prompts in batches of 1,024 tokens or more (`-ub 1024` or
`-ub 2048`), and models of the Qwen3.5 / Qwen3.8 family (`qwen35` in llama.cpp). Other models get no gain so far.

**Needs:** `cuda-allreduce-lanes` (`apply.sh` adds it). On by default for two cards; three or more cards keep it off.

## Measured

Tesla V100 (PCIe 3.0 x4) + RTX 3090 (PCIe 4.0 x16), no CUDA P2P between them, Qwen3.8-27B Q8_0,
`GGML_CUDA_ALLREDUCE=split`, `llama-bench -sm tensor`, pp2048 in tokens/s, two rounds:

| | pp2048 |
|---|---|
| `-ub 512` | 727 / 731 |
| `-ub 1024` | 776 / 775 |
| **`-ub 1024`, with this patch** | **843 / 850 (+9 %)** |
| `-ub 2048` without it | 817 / 811 |

Two RTX 3090s with CUDA P2P, with the VRAMShare NCCL fork: pp2048 2,108 → 2,277, pp4096 2,067 → 2,247. With NVIDIA's
NCCL: +1 to +5 %. Three cards: +0.6 %, so it stays off there. Perplexity identical with and without (8 x 512 tokens).

## Use it

Apply, build with `-DGGML_CUDA=ON` (NCCL in the build), and run with `-sm tensor -ub 2048` (or 1024) on two cards.

- `GGML_META_ASYNC_AR=0` turns it off, `=1` on (also for three or more cards).
- `LLAMA_TP_CHUNKS=<k>` forces k token chunks per layer (`0`: none). The default is 2 when each chunk gets at least
  512 tokens.

## Limits

- The overlap needs independent work between a layer's exchange and its next step. Only the `qwen35` model code is cut
  into token chunks for that so far.
- Smaller batches gain nothing: every chunk reads the weights again.

## What it changes

- `ggml-backend-meta.cpp`: an asynchronous all-reduce; a later step waits only for the results it reads.
- `ggml-cuda.cu`: NCCL's large all-reduces run on a separate high-priority stream.
- `src/models/qwen35.cpp`: each layer's output projection and feed-forward part in token chunks.

Three commits.
