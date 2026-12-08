# vulkan-iq-mmvq: faster generation for i-quant models on Vulkan

**What you get:** on Vulkan, models in IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_NL generate text faster. On
an RTX 3080, Qwen3.8-27B UD-IQ3_XXS went from 36 to 45 tokens per second, close to CUDA's 47.

**For:** llama.cpp built for Vulkan, on a card whose Vulkan driver has fast integer dot products. llama.cpp shows it at
start-up: `int dot: 1` in the `ggml_vulkan: 0 = ...` line. Unsloth's "UD" files of these types use them for most
layers.

**Needs:** nothing else. No setting to turn on.

## Measured

RTX 3080 12 GB, NVIDIA driver 580, every layer on the card, llama.cpp `8b8662c37` built twice from the same commit
(with and without the patch), `llama-bench -r 5`, two rounds each, run one after the other:

| Qwen3.8-27B UD-IQ3_XXS, tokens/s | prompt (pp512) | generation (tg128) |
|---|---|---|
| without the patch | 1,069 / 1,075 | 35.7 / 35.6 |
| **with the patch** | 1,083 / 1,077 | **44.9 / 44.3 (+25 %)** |
| CUDA, for comparison | 1,351 | 47.2 |

One matrix-vector product (4096 x 14336, `test-backend-ops -m perf`), microseconds, lower is better:

| Type | 1 token | 2 tokens | 4 tokens | CUDA, 1 token |
|---|---|---|---|---|
| IQ2_XXS | 47.2 → **31.0** | 65.2 → 35.6 | 110.6 → 67.7 | 36.3 |
| IQ2_XS | 47.2 → 40.8 | 73.1 → 39.8 | 110.4 → 70.2 | 40.6 |
| IQ2_S | 52.0 → 43.1 | 83.3 → 41.4 | 145.7 → 94.9 | 43.6 |
| IQ3_XXS | 66.2 → 47.1 | 89.0 → 52.3 | 129.8 → 70.8 | 42.4 |
| IQ3_S | 64.2 → 63.3 | 96.2 → 46.2 | 187.7 → 78.9 | 48.8 |
| IQ4_NL | 57.4 → 58.2 | 74.2 → 72.8 | 161.1 → 104.7 | 43.2 |

Checks: every MUL_MAT and MUL_MAT_ID case of `test-backend-ops` matches the CPU (2909 of 2909 and 1456 of 1456).
Perplexity with one token at a time (`-ub 1`, so every product goes through the new code): 5.8880 against 5.8884
without the patch (± 0.30).

## Use it

Apply, build with `-DGGML_VULKAN=ON`, run as usual.

To compare without rebuilding, `GGML_VK_DISABLE_MMVQ=1` sends every type back to llama.cpp's older path (this also
turns off the integer path of the types llama.cpp already had).

## Check it on your card

```bash
build/bin/test-backend-ops -b Vulkan0 -o MUL_MAT -p iq3_xxs
build/bin/test-backend-ops -b Vulkan0 -o MUL_MAT_ID -p iq3_xxs
```

Expected: every line `OK`, and at the end `... tests passed`. Repeat for the other types you use.

## Limits

- Tested on one card, an RTX 3080 (NVIDIA, Linux). On AMD and Intel cards with `int dot: 1` llama.cpp picks the same
  new code for these types; that is not tested yet.
- Prompts do not get faster: they use another path.
- A card without integer dot products (for example a Radeon RX 470) does not change.
- Batches of 5 tokens and more take another path and do not change.

## What it changes

Vulkan's integer-dot matrix-vector shader (`mul_mat_vecq`) learns six more types; CUDA has had the same path for them.
Four files under `ggml/src/ggml-vulkan/`, one commit.
