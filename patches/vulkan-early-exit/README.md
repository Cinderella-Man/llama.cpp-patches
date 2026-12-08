# vulkan-early-exit: no crash at exit with NVIDIA's 615 driver

**What you get:** llama.cpp built for Vulkan no longer crashes as it exits with NVIDIA's 615 driver. Without the
patch, now and then a program ends with `Segmentation fault`, `double free or corruption` or `corrupted size vs.
prev_size` after it has printed everything. The printed results are complete either way.

**For:** Vulkan on NVIDIA, driver 615. The crash comes when shaders were compiled, so mostly in the first runs after
an update of llama.cpp or the driver. Never seen on drivers 580 or 595. Other drivers see no change.

**Needs:** nothing else.

## Measured

One RTX 3090, driver 615. The same llama.cpp tree with every patch of this repository, built with and without this
one. `test-backend-ops perf -o MUL_MAT -p "n=2,"` runs about a minute and compiles about a hundred shaders.

| Runs that crashed at exit | shader cache empty | shader cache full | shader cache off |
|---|---|---|---|
| without the patch | 9 of 80 | 0 of 50 | 1 of 30 |
| this patch's first version | 2 of 80 | 0 of 50 | 0 of 30 |
| **this version** | **0 of 30** | 0 of 50 | **0 of 30** |

`llama-bench` with Qwen3.8-27B UD-IQ2_XXS, shader cache empty: 2 of 10 crashed without the patch, 2 of 10 with the
first version, 0 of 10 with this version. Unpatched llama.cpp crashed the same way: 2 of 50 runs with the cache empty.

The crash is rare and random, so counts this small say little on their own. A closer look says more. At exit, NVIDIA's
driver dismantles its shader compiler while its own compile threads may still be at work. In 20 runs of each build, a
driver thread was still compiling at that moment in 16 runs without the patch, in 17 with the first version, and in
none with this version.

Speed does not change: the same 33 matrix kernels took the same time with both versions (median difference 0.1 %,
50 runs each).

The first version was measured on an RTX 2060 + RTX 3060 with tensor-parallel `llama-bench` and an empty shader cache:
3 crashes in 4 runs without it, 0 in 4 with it, at the same speed.

## Use it

Apply and build with `-DGGML_VULKAN=ON`. `GGML_VK_EXIT_DEBUG=1` prints each card as it is released at exit.

## What it changes

llama.cpp never released its Vulkan devices. NVIDIA's 615 driver compiles shaders in threads of its own. At exit it
dismantles its compiler first and stops those threads afterwards, and a thread still at work then can crash. The patch
releases the devices at exit before the compiler goes; releasing a device makes the driver finish and stop its compile
threads.

Exit steps run newest first, and the driver adds its own the first time it compiles a shader. So the patch registers
its step again after every shader it compiles, and the step runs once. The first version registered it only when a
card was set up, which put it after the driver's. One commit, `ggml-vulkan.cpp`.
