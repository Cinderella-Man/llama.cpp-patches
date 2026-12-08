#!/bin/bash
# Kept for clones made when this repository was llama.cpp-patches: the llama.cpp patches and their apply.sh now live
# in ggml-org/llama.cpp/. This forwards there, with the same arguments.
echo "note: apply.sh moved to ggml-org/llama.cpp/apply.sh (this repository is now Cinderella-Man/patches)" >&2
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ggml-org/llama.cpp/apply.sh" "$@"
