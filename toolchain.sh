# Sourced by build.sh and test.sh: compile <source> <program> [precision]
# [options, -O3 if none]. nvcc, cuBLAS and the headers are those ./install.sh puts in .venv; no
# system CUDA toolkit is needed.
#
# The precisions `cpu` and `cpu64` are float32 and float64 on the CPU, for this machine's own: g++
# alone builds them. With CPU=1 set, nothing else is asked for and nvcc may be missing.
#
# Programs are at a fixed address (-no-pie): the endgame solver looks up much, and is 2% faster so.
#
# To build for other machines: GPU_ARCH="sm_89 sm_90" for those kinds of GPU, CPU_ARCH=x86-64-v3
SITE=$(ls -d "${VENV:-.venv}"/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
[ -n "$CPU" ] || [ -x "$SITE/bin/nvcc" ] || { echo "no nvcc in .venv: run ./install.sh, or use --cpu" >&2; exit 1; }
[ -z "$SITE" ] || SITE=$(cd "$SITE" && pwd)

compile() {
    local source=$1 program=$2 precision arch archs=()
    precision=$(printf '%s' "${3:-bf16}" | tr '[:lower:]' '[:upper:]')
    shift $(($# < 3 ? $# : 3))
    [ $# -gt 0 ] || set -- -O3
    case $precision in
        CPU*)
            precision=${precision#CPU}
            g++ -std=c++20 "$@" -fno-pie -no-pie -march="${CPU_ARCH:-native}" -DPRECISION_FLOAT"${precision:-32}" -I. -Wall -x c++ "$source" -o "$program"
            return ;;
    esac
    for arch in $GPU_ARCH; do archs+=("-gencode=arch=compute_${arch#sm_},code=$arch"); done
    # g++ links: nvcc would first link the kernels of several files, and there is only one
    "$SITE/bin/nvcc" -std=c++20 "$@" "${archs[@]:--arch=native}" -DPRECISION_"$precision" -I. -I"$SITE/include" \
        -Xcompiler -Wall,-fno-pie -c "$source" -o "$program.o" &&
        g++ -no-pie "$program.o" -o "$program" -L"$SITE/lib" -lcudart_static -ldl -lrt -lpthread \
            "$SITE/lib/libcublas.so.13" -Wl,-rpath,"$SITE/lib" && rm "$program.o"
}
