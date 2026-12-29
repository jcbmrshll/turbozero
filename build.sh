#!/bin/bash
# Builds a game's training program, games/<name>/train.cu, into build/<name>:
#
#   ./build.sh othello
#   ./build.sh core/tests/toy      a game elsewhere, by its folder
#   ./build.sh othello --precision float32    in another number type (core/real.h)
cd "$(dirname "$0")" || exit 1
. ./toolchain.sh
game=${1:?a game is needed: ./build.sh <game>} dir=games/$1
[ -d "$dir" ] || dir=${game%/}
[ -e "$dir/train.cu" ] || { echo "no games/$game/train.cu" >&2; exit 1; }
mkdir -p build
compile "$dir/train.cu" "build/$(basename "$dir")" "${3:-}" && echo "build/$(basename "$dir")"
