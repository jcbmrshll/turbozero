#!/bin/bash
# Builds and runs the C++ and CUDA tests, side by side:
#
#   ./test.sh                      all of them
#   ./test.sh core connect_four    the core's and one game's
#
# A test is a program, core/tests/*_test.cu or games/<name>/tests/*_test.cu, that exits 0 if it
# passes. A line "// precision: float64" at its top picks its number type (core/real.h).
cd "$(dirname "$0")" || exit 1
. ./toolchain.sh

# the core knows no game: it builds alone, and names none
if grep -rnE --include='*.h' --include='*.cu' --include='*.cuh' --include='*.cpp' '#include.*games/' core; then
    echo "FAILED  core/ includes a game's file" >&2
    exit 1
fi

dirs=()
for part in "${@:-all}"; do
    case $part in
        all) dirs+=(core); for d in games/*/; do [ -d "$d" ] && dirs+=("${d%/}"); done ;;
        core) dirs+=(core) ;;
        *) [ -d "games/$part" ] || { echo "no games/$part" >&2; exit 2; }; dirs+=("games/$part") ;;
    esac
done

mkdir -p build/tests
one() { # one <directory> <source>: builds it if anything it may include is newer, then runs it
    local name program precision
    name=$(echo "${2%.cu}" | tr / -) program=build/tests/$(echo "${2%.cu}" | tr / -)
    precision=$(sed -n '1,3s|^// precision: ||p' "$2")
    if [ ! -x "$program" ] || [ -n "$(find toolchain.sh core "$1" -newer "$program" \
        \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.cpp' -o -name toolchain.sh \) -print -quit)" ]; then
        compile "$2" "$program" "$precision" >"$program.log" 2>&1 || { echo "FAILED  $name: build"; cat "$program.log"; return 1; }
    fi
    if "$program" >"$program.log" 2>&1; then echo "ok      $name: $(tail -n 1 "$program.log")"
    else echo "FAILED  $name"; cat "$program.log"; return 1; fi
}

pids=() status=0
for dir in "${dirs[@]}"; do
    for source in "$dir"/tests/*_test.cu; do
        [ -e "$source" ] || continue
        while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-6}" ]; do sleep 0.05; done
        one "$dir" "$source" &
        pids+=($!)
    done
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
