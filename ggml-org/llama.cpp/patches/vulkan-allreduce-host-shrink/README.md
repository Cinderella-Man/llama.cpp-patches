# vulkan-allreduce-host-shrink: tensor split on Vulkan keeps its speed after a long prompt

**Retired 2026-12-10:** llama.cpp master includes its own fix ([PR #34027](https://github.com/ggml-org/llama.cpp/pull/34027),
merged 2026-12-10); this patch is no longer in the series. Kept for the measurements and the cause.

**What you get:** with `-sm tensor` on Vulkan and an AMD card among the cards, generation stays at full speed after a
long prompt. On an RTX 3080 + Radeon RX 6800 XT, Yi-1.5-6B generated 47 tokens per second after a 3,000-token prompt
in `llama-server`, instead of 16.

**For:** `-sm tensor` on Vulkan with an AMD card (Mesa's RADV driver). Without an AMD card nothing should change; not
measured.

**Needs:** nothing else. It works with or without `vulkan-allreduce-shared-vram`.

**Upstream:** the same bug is [llama.cpp issue #33332](https://github.com/ggml-org/llama.cpp/issues/33332), reported
first (2026-11-29, 4 x RX 580) with a similar shrink fix, and a second report there found the same cause. The Vulkan
backend's maintainer fixes it another way in [PR #34027](https://github.com/ggml-org/llama.cpp/pull/34027) (private
staging buffers for AMD, no imported host memory). On the same RTX 3080 + RX 6800 XT, that PR fixed it as well,
with no measurable cost (generation after a 1,024-token prompt 48.8; fresh 49.05). Once it is merged, this patch is
not needed.

## Measured

RTX 3080 12 GB + Radeon RX 6800 XT 16 GB (both on PCIe 3.0 x4), Yi-1.5-6B f16, `-sm tensor -ts 1,1`, Vulkan on both
cards, llama.cpp `aace1f594` (this file is the same at `5c28615b8`), tokens per second:

| Generating, after prompts of 16 / 64 / 256 / 1,024 / 16 tokens in one context | |
|---|---|
| stock | 48.6 / 48.2 / 35.8 / 19.2 / **19.2** |
| **with this patch** | 48.5 / 48.8 / 48.4 / 48.6 / **48.8** |

| 32K context, prompt / generating, after 512 / 4K / 16K / 32.5K tokens | |
|---|---|
| stock | 85 / 17.5, 511 / 18.1, 1,064 / 17.9, 815 / 17.7 |
| **with this patch** | 1,187 / 48.4, 1,340 / 47.4, 1,062 / 46.3, 823 / 43.6 |

`llama-server`, chat requests with a 3,013-token prompt: generating 15.6-16.2 → **46.1-47.4**, reading the prompt
1,391 → 1,345-1,367 (the same within run-to-run spread). `llama-bench` (no prompt before generating): unchanged, 49.1.

## Why

The cards exchange their partial sums through a buffer in system RAM, imported into every card. It grows to the
largest exchange (a 512-token batch of a 4,096-wide model: 8 MiB, twice) and never shrank. On an AMD card, imported
system memory is a "userptr" buffer, and the kernel driver re-checks every page of every such buffer at each command
submission (RADV submits every buffer each time). Generation submits a few hundred times per token, so after one long
prompt every token paid for the whole buffer: `bpftrace` counted 0.55 s of every second in
`amdgpu_hmm_range_get_pages` during generation, against 0.05 s with the small buffer.

## Use it

Apply and build. Nothing to switch on.

## What it changes

`ggml/src/ggml-vulkan/ggml-vulkan-comm.cpp`, `ggml_backend_vk_comm_ensure`: once an exchange is 1 MiB or smaller again
and the buffer is larger, it is reallocated at the size needed. That costs one pause of both cards at the first
generated token after a prompt. One commit.
