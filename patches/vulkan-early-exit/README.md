# vulkan-early-exit: no crash at exit with NVIDIA's 615 driver

**What you get:** llama.cpp built for Vulkan no longer crashes when it exits (`Segmentation fault` after the results
are printed) with NVIDIA's 615 driver.

**For:** Vulkan on NVIDIA, driver 615. Other drivers are not affected and see no change.

**Needs:** nothing else.

## Measured

RTX 2060 + RTX 3060, driver 615, tensor-parallel `llama-bench` with an empty shader cache: crashed at exit in 3 of 4
runs without the patch, 0 of 4 with it, at the same speed. Never seen on drivers 580 or 595, or with a warm cache.

## Use it

Apply and build with `-DGGML_VULKAN=ON`. `GGML_VK_EXIT_DEBUG=1` prints each card as it is released at exit.

## What it changes

llama.cpp never released its Vulkan devices, so they outlived NVIDIA's driver libraries, which the 615 driver unloads
at exit while its shader compiler may still run. The patch releases the devices in an exit handler that runs before
the driver's. One commit, `ggml-vulkan.cpp`.
