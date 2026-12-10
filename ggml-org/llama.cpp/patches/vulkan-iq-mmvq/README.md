# vulkan-iq-mmvq: faster generation for i-quant models on Vulkan

**What you get:** on Vulkan, models in IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_NL generate text faster. On
an RTX 3080, Qwen3.8-27B UD-IQ3_XXS went from 36 to 45 tokens per second, close to CUDA's 47. On an AMD card (RX 6800
XT) one chat answers as fast as before and four answers at once run 43 % faster.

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

RTX 3080 12 GB + Radeon RX 6800 XT 16 GB (Mesa's RADV driver), llama.cpp `64aa64d1d` with and without this patch,
each card alone, Qwen3.8-27B UD-IQ3_XXS, `llama-bench -p 0 -n 128 -r 5`, two rounds, tokens/s:

| | without | with the patch |
|---|---|---|
| RTX 3080 (NVIDIA 580.178.04) | 36.6 / 36.8 | **45.1 / 45.0** |
| RX 6800 XT | 33.6 / 33.5 | 33.5 / 33.5 |

RTX 3090 (NVIDIA 615.71.09), the same llama.cpp, UD-IQ2_XXS, `-r 3`: 39.9 without, **47.1** with the patch.

The RX 6800 XT generating several answers at once (`llama-batched-bench -npl 1,2,4`), tokens/s: without the patch
32.9 / 54.6 / 69.6, with it 32.9 / **58.9 / 99.3**.

The patch's first commit alone made the RX 6800 XT slower for one answer (30.5 against 33.5). Timed one at a time, its
new kernels are 25-55 % faster on that card, but in the model the matrices with fewer rows (5,120) read slower and only
the large ones (17,408 rows) gained. The second commit keeps llama.cpp's older path for one-token products of these
six types on AMD cards; batches of two to four tokens keep the new one. `test-backend-ops` matches the CPU on both cards
(MUL_MAT 528/528, MUL_MAT_ID 177/177 for the IQ types).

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

- Tested on NVIDIA (RTX 3080, RTX 3090; a reader's RTX 2060 on Windows) and one AMD card (RX 6800 XT, RDNA 2). Other
  AMD generations (GCN, RDNA 3 and 4) get the same rule as the RX 6800 XT, untested. Intel cards with `int dot: 1` take
  the new code for these types; not tested.
- Prompts do not get faster: they use another path.
- A card without integer dot products (for example a Radeon RX 470) does not change.
- Batches of 5 tokens and more take another path and do not change.

## What it changes

Vulkan's integer-dot matrix-vector shader (`mul_mat_vecq`) learns six more types; CUDA has had the same path for them.
Four files under `ggml/src/ggml-vulkan/`, two commits: the shaders, then the rule that keeps one-token products of
these types on AMD cards on the older path. Also [llama.cpp PR #34121](https://github.com/ggml-org/llama.cpp/pull/34121).
