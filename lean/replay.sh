#!/usr/bin/env bash
# Usage: bash replay.sh /path/to/mathlib4 /path/to/author-repository /new/output-directory [module ...]
# PATH must contain the official Lean/Lake 4.24.0 toolchain. Both Git repositories are read-only.
set -euo pipefail
if (( $# < 3 )); then
  echo "usage: $0 MATHLIB_DIR AUTHOR_REPO OUTPUT_DIR [MODULE...]" >&2
  exit 64
fi
src="$(cd -- "$(dirname -- "$0")" && pwd -P)"
math="$(cd -- "$1" && pwd -P)"
author="$(cd -- "$2" && pwd -P)"
mkdir -p -- "$3"
out="$(cd -- "$3" && pwd -P)"
shift 3
test "$(git -C "$math" rev-parse HEAD)" = f897ebcf72cd16f89ab4577d0c826cd14afaafc7
test "$(git -C "$author" rev-parse HEAD)" = cb374ec23ceb2db6fd827fa88c400dd51a0a979c
LEAN="$(command -v lean)"
LAKE="$(command -v lake)"
ver="$("$LEAN" --version)"
[[ "$ver" == *"version 4.24.0"* && "$ver" == *"797c613eb9b6d4ec95db23e3e00af9ac6657f24b"* ]]
echo "$ver"
"$LAKE" --version
printf "Mathlib commit %s\nAuthor commit %s\n" "$(git -C "$math" rev-parse HEAD)" "$(git -C "$author" rev-parse HEAD)"
deps="$(cd -- "$math" && "$LAKE" env printenv LEAN_PATH)"
export LEAN_PATH="$out:$deps"
build() {
  local d="$1"
  local f="$2"
  local name="${f%.lean}"
  local status=0
  "$LEAN" --root="$d" -DwarningAsError=true -o "$out/$name.olean" "$d/$f" >"$out/$name.log" 2>&1 || status=$?
  cat -- "$out/$name.log"
  printf 'LEAN_EXIT %s %d\n' "$name" "$status"
  return "$status"
}
for module in BlindAttain33 BlindFinite30 BlindRow33 BlindLink33 BlindWhite33 BlindMSE33; do
  build "$author/lean" "$module.lean" || exit $?
done
if (( $# == 0 )); then
  set -- VectorRefresh SlicedRefresh WhiteWitness SpectrumMass FiniteBayes
fi
for module in "$@"; do
  build "$src" "$module.lean" || exit $?
done

