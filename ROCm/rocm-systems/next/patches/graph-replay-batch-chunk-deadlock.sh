#!/bin/sh
# graph-replay-batch-chunk-deadlock on rocm-systems release/therock-10.2: nothing to apply. Upstream 10.2 clamps the
# HIP-graph replay chunk to the hardware queue itself (rocvirtual.cpp: kPeriod = std::min<size_t>(
# DEBUG_HIP_GRAPH_BATCH_SIZE, sw_queue_size)), which is what the 10.1 patch added. This driver keeps the name, so a
# build script that runs every patch of the 10.1 series in order works unchanged, and fails if the clamp is missing.
set -eu
SRC="${1:-/rocm-systems-src}"
ROCVIRTUAL_FILE="$SRC/projects/clr/rocclr/device/rocm/rocvirtual.cpp"
if grep -q "std::min<size_t>(DEBUG_HIP_GRAPH_BATCH_SIZE, sw_queue_size)" "$ROCVIRTUAL_FILE"; then
    echo "graph-replay-batch-chunk-deadlock: upstream already clamps the chunk to the queue; nothing applied"
    exit 0
fi
echo "FATAL: $ROCVIRTUAL_FILE has no chunk clamp: this tree needs the 10.1 patch (ROCm/rocm-systems/patches/)" >&2
exit 1
