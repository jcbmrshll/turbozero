# Sourced by build.sh and test.sh: compile <source> <program> [precision]
# [options, -O3 if none]. nvcc, cuBLAS and the headers are those ./install.sh puts in .venv; no
# system CUDA toolkit is needed.
#
# The precisions `cpu` and `cpu64` are float32 and float64 on the CPU, for this machine's own: g++
# alone builds them. With CPU=1 set, nothing else is asked for and nvcc may be missing.
SITE=$(ls -d "${VENV:-.venv}"/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
[ -n "$CPU" ] || [ -x "$SITE/bin/nvcc" ] || { echo "no nvcc in .venv: run ./install.sh, or use --cpu" >&2; exit 1; }
[ -z "$SITE" ] || SITE=$(cd "$SITE" && pwd)

compile() {
    local source=$1 program=$2 precision
    precision=$(printf '%s' "${3:-bf16}" | tr '[:lower:]' '[:upper:]')
    shift $(($# < 3 ? $# : 3))
    [ $# -gt 0 ] || set -- -O3
    case $precision in
        CPU*)
            precision=${precision#CPU}
            g++ -std=c++20 "$@" -march=native -DPRECISION_FLOAT"${precision:-32}" -I. -Wall -x c++ "$source" -o "$program"
            return ;;
    esac
    # g++ links: nvcc would first link the kernels of several files, and there is only one
    "$SITE/bin/nvcc" -std=c++20 "$@" -arch="${GPU_ARCH:-native}" -DPRECISION_"$precision" -I. -I"$SITE/include" \
        -Xcompiler -Wall -c "$source" -o "$program.o" &&
        g++ "$program.o" -o "$program" -L"$SITE/lib" -lcudart_static -ldl -lrt -lpthread \
            "$SITE/lib/libcublas.so.13" -Wl,-rpath,"$SITE/lib" && rm "$program.o"
}
