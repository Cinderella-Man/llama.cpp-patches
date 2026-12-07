#!/usr/bin/env bash
# Apply patches from this collection to a llama.cpp git checkout, as commits.
#
#   apply.sh [options] NAME...     the named patches, plus the ones they need
#   apply.sh [options] --all       every patch
#   apply.sh --list                what is here
#
# Options:
#   -C DIR          the llama.cpp checkout (default: the current directory)
#   --branch NAME   first create (or reset) branch NAME at the current commit and switch to it
#
# Each patch becomes one or more commits on the current branch. A patch that is already there is skipped.
# If a patch does not apply, nothing is left behind: the checkout goes back to the commit it was on.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dir=.
branch=
all=
list=
want=()

die() { echo "apply.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case $1 in
    -C) dir=${2:?-C needs a directory}; shift 2 ;;
    --branch) branch=${2:?--branch needs a name}; shift 2 ;;
    --all) all=1; shift ;;
    --list) list=1; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) want+=("$1"); shift ;;
  esac
done

series=()
while read -r line; do
  case $line in ''|'#'*) continue ;; esac
  series+=("$line")
done < "$here/series"

meta() { # meta NAME FIELD
  ( summary= backend= status= depends= switches=
    # shellcheck disable=SC1090
    . "$here/patches/$1/META"
    eval "printf '%s' \"\$$2\"" )
}

if [ -n "$list" ]; then
  for p in "${series[@]}"; do
    printf '%-30s %-13s %-7s %s\n' "$p" "$(meta "$p" status)" "$(meta "$p" backend)" "$(meta "$p" summary)"
    d=$(meta "$p" depends); [ -z "$d" ] || printf '%-30s needs: %s\n' "" "$d"
  done
  exit 0
fi

if [ -n "$all" ]; then
  want=("${series[@]}")
fi
[ ${#want[@]} -gt 0 ] || die "name the patches to apply, or --all (--list shows them)"

# The chosen patches and everything they need, in series order.
declare -A chosen=()
add() {
  [ -f "$here/patches/$1/META" ] || die "no patch named '$1' (--list shows them)"
  [ -n "${chosen[$1]:-}" ] && return
  chosen[$1]=1
  local d
  for d in $(meta "$1" depends); do add "$d"; done
}
for p in "${want[@]}"; do add "$p"; done
order=()
for p in "${series[@]}"; do [ -n "${chosen[$p]:-}" ] && order+=("$p"); done

# The checkout: llama.cpp, a clean tree, no git am or rebase in progress.
cd "$dir" 2>/dev/null || die "no directory $dir"
top=$(git rev-parse --show-toplevel 2>/dev/null) || die "$dir is not a git checkout (clone llama.cpp with git first)"
cd "$top"
[ -f ggml/src/ggml-backend.cpp ] && [ -f src/llama.cpp ] || die "$top does not look like llama.cpp"
gitdir=$(git rev-parse --git-dir)
[ ! -d "$gitdir/rebase-apply" ] && [ ! -d "$gitdir/rebase-merge" ] ||
  die "a git am or rebase is in progress in $top; finish or abort it first"
git diff --quiet && git diff --cached --quiet ||
  die "$top has uncommitted changes; commit or stash them first (git stash)"

# git am needs a committer; use a neutral one when none is configured.
if ! git var GIT_COMMITTER_IDENT >/dev/null 2>&1; then
  export GIT_COMMITTER_NAME="llama.cpp-patches" GIT_COMMITTER_EMAIL="llama.cpp-patches@localhost"
fi

if [ -n "$branch" ]; then
  git switch -q -C "$branch"
fi
start=$(git rev-parse HEAD)

rollback() {
  git am --abort >/dev/null 2>&1 || true
  git reset -q --hard "$start"
}

# A patch counts as applied when the subjects of all its commits are in the recent history.
recent=$(git log -n 2000 --format=%s)
subject() { # the subject of a format-patch file, unwrapped
  awk '/^Subject: /{s=substr($0,10); f=1; next} f && /^[ \t]/{s=s $0; next} f{print s; exit}' "$1" |
    sed -e 's/^\[PATCH[^]]*\] //' -e 's/[[:space:]][[:space:]]*/ /g'
}
applied() {
  local f
  for f in "$here/patches/$1"/*.patch; do
    grep -qxF -- "$(subject "$f")" <<<"$recent" || return 1
  done
}

done_list=()
for p in "${order[@]}"; do
  if applied "$p"; then
    echo "= $p: already applied, skipped"
    continue
  fi
  echo "+ $p"
  if ! out=$(git am -q -3 --no-gpg-sign "$here/patches/$p"/*.patch 2>&1); then
    echo >&2
    grep -E '^(CONFLICT|error: patch failed|Patch failed at)' <<<"$out" | sed 's/^/  /' >&2 || true
    echo "apply.sh: $p does not apply to this llama.cpp ($(git log -1 --format='%h %cs' "$start"))." >&2
    rollback
    echo "Nothing was changed: the checkout is back at $(git rev-parse --short "$start")." >&2
    echo "The patches were last tested on llama.cpp $(cut -c1-9 "$here/BASE"); to use them now:" >&2
    args=${want[*]}; [ -z "$all" ] || args=--all
    echo "  git -C $top switch -c patched $(cat "$here/BASE") && $0 -C $top $args" >&2
    echo "The daily check at github.com/Cinderella-Man/llama.cpp-patches/actions says when a refresh is out." >&2
    exit 2
  fi
  done_list+=("$p")
done

echo
if [ ${#done_list[@]} -eq 0 ]; then
  echo "Nothing to do: every chosen patch is already applied."
  exit 0
fi
echo "Applied ${#done_list[@]} patch(es) on $(git rev-parse --short "$start") as $(git rev-list --count "$start"..HEAD) commit(s)."
echo "To undo: git -C $top reset --hard $(git rev-parse --short "$start")"

backends=" "
for p in "${done_list[@]}"; do backends+="$(meta "$p" backend) "; done
echo
echo "Build (pick your backend):"
case $backends in *" vulkan "*) echo "  cmake -B build -DGGML_VULKAN=ON && cmake --build build -j" ;; esac
case $backends in *" cuda "*) echo "  cmake -B build -DGGML_CUDA=ON && cmake --build build -j" ;; esac
case $backends in *" vulkan "*|*" cuda "*) ;; *) echo "  cmake -B build && cmake --build build -j   (add -DGGML_CUDA=ON or -DGGML_VULKAN=ON)" ;; esac
for p in "${done_list[@]}"; do
  s=$(meta "$p" switches)
  [ -z "$s" ] || echo "Settings of $p: $s (see patches/$p/README.md)"
done
