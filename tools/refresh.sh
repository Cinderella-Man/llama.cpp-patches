#!/usr/bin/env bash
# For maintainers: carry every patch to a newer llama.cpp and write the patch files again.
#
#   tools/refresh.sh LLAMA_DIR [REF]   start: a temporary worktree of the llama.cpp clone LLAMA_DIR at REF
#                                      (default: llama.cpp's master, fetched now), every patch applied with a
#                                      three-way merge, then exported again
#   tools/refresh.sh --in WORKTREE     go on after fixing a conflict there (git am --continue first)
#
# The patch files and BASE are rewritten in place; review with git diff, then commit. Patches are matched to
# commits by their subjects, so a subject must not change while a patch is being refreshed.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
die() { echo "refresh.sh: $*" >&2; exit 1; }

series=()
while read -r line; do
  case $line in ''|'#'*) continue ;; esac
  series+=("$line")
done < "$here/series"

subject() {
  awk '/^Subject: /{s=substr($0,10); f=1; next} f && /^[ \t]/{s=s $0; next} f{print s; exit}' "$1" |
    sed -e 's/^\[PATCH[^]]*\] //' -e 's/[[:space:]][[:space:]]*/ /g'
}

if [ "${1:-}" = --in ]; then
  wt=$(cd "${2:?--in needs the worktree}" && pwd)
  base=$(cat "$wt/../refresh-base") || die "$wt was not made by refresh.sh"
else
  llama=${1:?usage: tools/refresh.sh LLAMA_DIR [REF] | --in WORKTREE}
  cd "$llama"
  if [ -n "${2:-}" ]; then
    base=$(git rev-parse --verify "$2^{commit}")
  else
    git fetch -q https://github.com/ggml-org/llama.cpp.git master
    base=$(git rev-parse FETCH_HEAD)
  fi
  tmp=$(mktemp -d)
  wt=$tmp/llama.cpp
  git worktree add -q --detach "$wt" "$base"
  echo "$base" > "$tmp/refresh-base"
fi
cd "$wt"
git var GIT_COMMITTER_IDENT >/dev/null 2>&1 ||
  export GIT_COMMITTER_NAME="llama.cpp-patches" GIT_COMMITTER_EMAIL="llama.cpp-patches@localhost"
[ ! -d "$(git rev-parse --git-dir)/rebase-apply" ] || die "a git am is still open in $wt: finish it (git am --continue)"

# The commit of a patch file in base..HEAD, by subject (empty when not applied).
commit_of() {
  git log --format='%H%x09%s' "$base"..HEAD | awk -F'\t' -v s="$(subject "$1")" '$2 == s { print $1; exit }'
}

for g in "${series[@]}"; do
  missing=
  for f in "$here/patches/$g"/*.patch; do [ -n "$(commit_of "$f")" ] || missing=1; done
  [ -n "$missing" ] || { echo "= $g"; continue; }
  echo "+ $g"
  git am -q -3 --no-gpg-sign "$here/patches/$g"/*.patch || {
    echo
    echo "$g needs a hand. In $wt: fix the conflict, git add the files, git am --continue."
    echo "Then: $0 --in $wt"
    exit 2
  }
done

# Export each patch again: its commits are consecutive, in the order of its files.
for g in "${series[@]}"; do
  commits=()
  for f in "$here/patches/$g"/*.patch; do commits+=("$(commit_of "$f")"); done
  first=${commits[0]} last=${commits[${#commits[@]}-1]}
  [ "$(git rev-list --count "$first^..$last")" -eq ${#commits[@]} ] ||
    die "the commits of $g are not consecutive in $wt"
  rm -f "$here/patches/$g"/*.patch
  git format-patch -q --zero-commit --no-signature -o "$here/patches/$g" "$first^..$last"
done
echo "$base" > "$here/BASE"
echo
echo "Exported against llama.cpp $(git log -1 --format='%h %cs' "$base"). Review: git -C $here diff --stat"
echo "The worktree can go: git worktree remove $wt"
