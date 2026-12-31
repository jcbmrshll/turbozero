#!/bin/bash
# Builds a game's training program, games/<name>/train.cu, into build/<name>:
#
#   ./build.sh othello
#   ./build.sh core/tests/toy      a game elsewhere, by its folder
#   ./build.sh othello --precision float32    in another number type (core/real.h)
#   ./build.sh connect_four --cpu             to run without a GPU, into build/<name>-cpu
#   ./build.sh othello/12x128/generate.cu     another program of a game, into build/generate
cd "$(dirname "$0")" || exit 1
CPU=
if [ "$2" = --cpu ]; then CPU=1; fi
. ./toolchain.sh
game=${1:?a game is needed: ./build.sh <game>} dir=games/$1
[ -e "$dir" ] || dir=${game%/}
source=$dir/train.cu
if [ -f "$dir" ]; then source=$dir dir=$(dirname "$dir"); fi
[ -e "$source" ] || { echo "no games/$game/train.cu" >&2; exit 1; }
mkdir -p build
name=$(basename "$game" .cu) precision=${3:-}
program=build/$name${CPU:+-cpu}
[ -z "$CPU" ] || precision=cpu
compile "$source" "$program" "$precision" && echo "$program" && exit
[ -z "$CPU" ] || grep -lE 'cublas[A-Z]|__shared__|__syncthreads' "$dir"/*.cuh |
    sed 's|$| is for the GPU only: it calls cuBLAS or synchronizes threads itself (core/README.md)|' >&2
exit 1
