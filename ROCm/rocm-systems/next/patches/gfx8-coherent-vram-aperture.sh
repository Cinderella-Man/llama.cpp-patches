#!/bin/sh
# Apply gfx8-coherent-vram-aperture.patch with `git apply`, then make sure that the hunk landed. That patch file gives
# the reason and the change.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-coherent-vram-aperture.patch"
FMM="$SRC/projects/rocr-runtime/libhsakmt/src/fmm.c"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }

if git -C "$SRC" apply --check --reverse "$PATCH" 2>/dev/null; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

if ! grep -q "hsakmt_get_gfxv_by_node_id(ctx, node_id) < 0x090000" "$FMM"; then
    echo "FATAL: the gfx8 coherent VRAM aperture check is not in $FMM after git apply reported success" >&2
    exit 1
fi
echo "gfx8-coherent-vram-aperture patch applied and verified in $FMM"
