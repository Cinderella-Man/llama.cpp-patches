# tp-split-warning: a split that fits, when your cards differ in memory

**What you get:** with `-sm tensor` on cards with different amounts of free memory, llama.cpp warns at load and prints
a `--tensor-split` that fits (for example `--tensor-split 23,6`, `llama-bench -ts 23/6`). If a card still runs out,
the error names the card.

**For:** `-sm tensor` on cards of different sizes, for example an RTX 3060 12 GB with an RTX 2070 8 GB. Any backend.

**Needs:** nothing else.

Without `--tensor-split`, `-sm tensor` gives every card an equal share of each layer, so the smaller card runs out of
memory first. Layer split divides by free memory instead, and `--fit` does not handle `-sm tensor`.

## Measured

Two RTX 3090s, one with 17.5 GiB taken by another program (5.6 GiB free), Qwen3.8-27B Q4_K_M: the warning appears
and the suggested `-ts 23/6` runs. No warning with equal free memory or with layer split.

## Use it

Apply and build. The warning shows when free memory differs by more than 10 % and no split is set.

## What it changes

`src/llama.cpp`: the warning at load. `ggml-backend-meta.cpp`: an error line naming the card before the existing
stop, when its share cannot be allocated. One commit.
