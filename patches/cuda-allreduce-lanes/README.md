# cuda-allreduce-lanes: fast prompts and fast generation with -sm tensor

**What you get:** with `-sm tensor` on CUDA, prompts run at NCCL's speed and generation at the speed of llama.cpp's
own all-reduce, in one run. Without it you choose one or the other.

**For:** two cards in one model with `-sm tensor`, CUDA, llama.cpp built with NCCL. It helps most on cards that talk
through system RAM (different generations, slow slots).

**Needs:** nothing else. It is off until you set `GGML_CUDA_ALLREDUCE=split`.

An all-reduce is the step where the cards add up their parts of a layer. llama.cpp's own all-reduce is quickest for
small amounts (one token), NCCL for large ones (prompts). `split` sends each by its size.

## Measured

Tesla V100 (PCIe 3.0 x4) + RTX 3090 (PCIe 4.0 x16), driver 580.178.04, no CUDA P2P between the two, Qwen3.8-27B Q8_0,
`llama-bench -sm tensor -r 3`, tokens/s:

| all-reduce | pp512 | pp2048 | tg128 |
|---|---|---|---|
| llama.cpp's own | 673 | 647 | 34.8 |
| NCCL | 737 | 717 | 33.2 |
| **split** | **743** | **726** | **34.7** |

## Use it

```bash
GGML_CUDA_ALLREDUCE=split build/bin/llama-server -m model.gguf -ngl 99 -sm tensor
```

- `GGML_CUDA_ALLREDUCE_SPLIT=<bytes>`: the size from which NCCL takes over (default 262144, 256 KiB).
- `GGML_CUDA_NCCL_BF16_MIN_NE=<values>`: from which size NCCL sends 16-bit numbers instead of 32-bit (default 32768).
  On links through system RAM, `0` was faster at every size (+2 to +8 %), perplexity the same.

## Limits

- Measured on one pair. With CUDA P2P between the cards (same generation, P2P on), NCCL is already fast for small
  amounts and the gain is small.
- Without NCCL in the build, `split` runs llama.cpp's own all-reduce alone.

## What it changes

`ggml-cuda.cu`: the `split` route next to `nccl`, `internal` and `none`, and the two size settings. Two commits.
