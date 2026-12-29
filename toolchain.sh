# Sourced by build.sh and test.sh: compile <source> <program> [precision]
# [options, -O3 if none]. nvcc, cuBLAS and the headers are those ./install.sh puts in .venv; no
# system CUDA toolkit is needed.
SITE=$(ls -d "${VENV:-.venv}"/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
[ -x "$SITE/bin/nvcc" ] || { echo "no nvcc in .venv: run ./install.sh" >&2; exit 1; }
SITE=$(cd "$SITE" && pwd)

compile() {
    local source=$1 program=$2 precision
    precision=$(printf '%s' "${3:-bf16}" | tr '[:lower:]' '[:upper:]')
    shift $(($# < 3 ? $# : 3))
    [ $# -gt 0 ] || set -- -O3
    "$SITE/bin/nvcc" -std=c++20 "$@" -arch="${GPU_ARCH:-native}" -DPRECISION_"$precision" -I. -I"$SITE/include" \
        -Xcompiler -Wall "$source" -o "$program" -Xlinker "$SITE/lib/libcublas.so.13" -Xlinker -rpath -Xlinker "$SITE/lib"
}
