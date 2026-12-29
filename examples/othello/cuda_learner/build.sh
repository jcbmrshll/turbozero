#!/bin/sh
# Builds the learner and its tests into build/ (or $BUILD), with the nvcc, cuBLAS and
# headers JAX's CUDA wheels put in the repo's .venv (../../../install.sh): no system CUDA
# toolkit is needed. Only files that changed are compiled again.
set -eu
cd "$(dirname "$0")"
SITE=$(ls -d "${VENV:-../../../.venv}"/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
[ -x "$SITE/bin/nvcc" ] || { echo "no nvcc in the .venv: run ./install.sh at the repo's root" >&2; exit 1; }
SITE=$(cd "$SITE" && pwd)
OUT=${BUILD:-build}
mkdir -p "$OUT"
exec make -s -j "${JOBS:-6}" SITE="$SITE" OUT="$OUT" "$@"
