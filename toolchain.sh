# Sourced by build.sh and test.sh: compile <source> <program> [precision]. nvcc, cuBLAS and the
# headers are those ./install.sh puts in .venv; no system CUDA toolkit is needed.
SITE=$(ls -d "${VENV:-.venv}"/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
[ -x "$SITE/bin/nvcc" ] || { echo "no nvcc in .venv: run ./install.sh" >&2; exit 1; }
SITE=$(cd "$SITE" && pwd)

compile() {
    precision=$(printf '%s' "${3:-bf16}" | tr '[:lower:]' '[:upper:]')
    "$SITE/bin/nvcc" -std=c++20 -O3 -arch="${GPU_ARCH:-native}" -DPRECISION_"$precision" -I. -I"$SITE/include" \
        -Xcompiler -Wall "$1" -o "$2" -Xlinker "$SITE/lib/libcublas.so.13" -Xlinker -rpath -Xlinker "$SITE/lib"
}
