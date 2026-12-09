# ROCm runtime (ROCr, CLR) for gfx803

Lets ROCm 10.1's runtime start and run on Polaris cards (gfx803: Radeon RX 460-590), which AMD's own builds reject.

**Source:** the patches of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) at `8fdcf7b` (2026-10-06), author Schaka; under the license of the project they change. Each patch file keeps its author's header with the reason and the evidence. One is ours: `gfx8-coherent-vram-aperture` (`next/` only, 2026-12-09).

**Tested on:** ROCm/rocm-systems `7da43026e4f2` (release/therock-10.1) ([BASE](BASE)).

**Status:** applies at the pinned commit (checked 2026-12-08); built into both images of [tools/gfx803-build](../../tools/gfx803-build) and run on a Radeon RX 470 4 GB (2026-12-09): PyTorch, the copies these patches fix (864 copies from the card into pinned and registered memory, 0 wrong) and vLLM 0.35 run; with `gfx8-coherent-vram-aperture`, an NVIDIA card's writes into the RX 470's VRAM reach the RX 470's running kernels (VRAMShare's NCCL bridge, `vram2`); Linux 7.0 still needs the three runtime settings given there ([results](../../tools/gfx803-build/README.md#tested)). Experimental: the source repository's notes say the bugs these fix mostly show as silently wrong numbers, so a clean apply proves nothing about correctness.

| Patch | What it fixes (from its header) |
|---|---|
| `hsa-agent-rejects-legacy-doorbell` | HSA creates no agent for gfx803: accept the legacy doorbell types and their dispatch protocol |
| `opencl-gfx8-hardcoded-rejection` | a hardcoded rejection of every GFX8 device in CLR, and an image-query failure that disabled the device |
| `sdma-doorbell-missing-sfence` | the SDMA queue's doorbell store had no store fence before it (the AQL queue's has one) |
| `va-reuse-defer` | freed GPU virtual addresses reused at once while the GPU may still touch them; frees are deferred (every GPU; freed memory is held up to 256 frees / 1 GiB) |
| `va-reuse-defer-mapping` | follow-on to va-reuse-defer: keep deferred objects mapped |
| `va-reuse-defer-noremap` | undoes va-reuse-defer-mapping's re-map, which handed out addresses still mapped in the kernel |
| `pinned-release-system-scope` | pinned memory unlocked before the copy shader's writes left L2: a system-scope barrier first |
| `graph-replay-batch-chunk-deadlock` | HIP graph replay chunks larger than the hardware queue deadlocked |
| `d2h-staged-copy` | device-to-host copies into pinned/registered host memory go through a staging buffer instead of the copy engine (every GPU) |
| `d2h-null-dsthost` | the staged path wrote to address 0 for host-accessible device allocations |
| `aql-ring-queue-full-workaround` | restores the GFX7/8 double-mapped AQL ring that tells a full queue from an empty one |
| `gfx803-tc-invalidate-acquire-mem` | GFX7/8 ignore the AQL fence-scope bits: an explicit cache invalidate at command boundaries |
| `gfx8-coherent-vram-aperture` (ours, `next/` only) | GFX7/8 have no cache type per page, and uncached VRAM (`hipDeviceMallocUncached`) was cached anyway: it now goes into the process's uncached aperture, so a running kernel sees what another device writes into it |

## Changed here

- `d2h-null-dsthost`: the destination pointer adds the copy's destination offset (`realDstOrigin.c[0]`). The source version passed the buffer's start, so a device-to-host copy into host-accessible memory at a non-zero offset landed at offset 0. The driver's check string follows.

## Next: ROCm 10.2

[next/](next) holds the same set ported to rocm-systems `43fa692e568e` (release/therock-10.2), with its own
[BASE](next/BASE) and [series](next/series); the drivers are unchanged. All 11 apply there (checked 2026-12-08).
Built into the `next` image and run on the card ([results](../../tools/gfx803-build/README.md#tested)).

- `graph-replay-batch-chunk-deadlock` is dropped: 10.2 clamps the chunk to the ring itself
  (`std::min<size_t>(DEBUG_HIP_GRAPH_BATCH_SIZE, sw_queue_size)`). Its driver stays as a check that applies nothing,
  so a build script that runs the 10.1 series in order works unchanged.
- `va-reuse-defer`: 10.2 split the release into a locked helper and added `fmm_retire_stale_userptrs()`. The
  deferral moved into the helper; SVM-backed paged host memory (new in 10.2, no BO) and user-pointer
  registrations are released at once, as upstream does. The 10.1 version deferred user pointers too.
- `aql-ring-queue-full-workaround`: the double map is added to 10.2's new `AllocateNonPaged` ring allocation.
- `gfx803-tc-invalidate-acquire-mem`: 10.2 removed `WaitForQueueSlot()` (slot reservation now waits for room)
  and turned the pending-dispatch flag into a state flag; the fence follows both.
- The other seven merge unchanged.
- `gfx8-coherent-vram-aperture` is ours (2026-12-09), after the eleven: libhsakmt put every VRAM allocation in the
  cached aperture, so an RX 470 kernel never saw an NVIDIA card's writes into its VRAM (VRAMShare's NCCL bridge,
  `XCCL_TRANSPORT=vram2`). Its header gives the measurements. The recipe's `prepare.sh` appends patches that the
  reused `rocr-clr.sh` does not list to its loop, in the series' order.

## Apply

Each `patches/<name>.sh` applies its patch to a rocm-systems checkout and checks a marker; run them in [series](series) order:

```bash
for p in $(cat series); do sh patches/$p.sh ~/rocm-systems; done
```
