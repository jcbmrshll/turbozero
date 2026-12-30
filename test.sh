#!/bin/bash
# Builds and runs the C++ and CUDA tests, side by side:
#
#   ./test.sh                      all of them
#   ./test.sh core connect_four    the core's and one game's
#   ./test.sh --cpu [...]          the same without a GPU, or nvcc: g++ builds them for the CPU
#
# A test is a program, core/tests/*_test.cu or games/<name>/tests/*_test.cu, that exits 0 if it
# passes. A line "// precision: float64 bf16" at its top picks its number types (core/real.h): it is
# built in each, and those programs run in that order, so a later one can read what the first saved.
# A game whose network also runs on the CPU lists `cpu` last. Only those run with --cpu.
#
# The whole run should stay under 5 seconds. A program is rebuilt when a file it includes changes,
# with few optimizations as those take longer than they save. One that runs for over 2 seconds beside the
# others is run again alone, and fails if that takes over a second.
# JOBS programs are built at once, and 4 run: more would only wait for each other, as the driver starts
# programs on the GPU one after another.
cd "$(dirname "$0")" || exit 1
CPU=
if [ "$1" = --cpu ]; then CPU=1; shift; fi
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
# One queue to the GPU and not 8: a program starts and ends sooner. It can hide a missing wait between
# streams. The core's two wait for each other by CUDA's own rule; a test of code with more has to set it back
export CUDA_DEVICE_MAX_CONNECTIONS=1
slots() { # slots <file descriptor> <count>: that many can hold one at a time
    local pipe=build/tests/slots.$$
    mkfifo "$pipe" && eval "exec $1<>$pipe" && rm "$pipe" && printf "%$2s" >&"$1"
}
hold() { # hold <file descriptor> <command>
    local slot=$1 ok=0; shift
    IFS= read -rn1 -u"$slot"
    "$@" || ok=1
    printf ' ' >&"$slot"
    return $ok
}
slots 3 "${JOBS:-$(nproc)}"
slots 4 4
now() { date +%s%N; }
since() { local tenths=$((($(now) - $1) / 100000000)); echo "$((tenths / 10)).$((tenths % 10))"; }
stale() { # stale <program>: whether a file it was built from has changed, or is gone
    local file
    [ -x "$1" ] || return 0
    for file in test.sh toolchain.sh $(sed 's/^[^:]*://; s/\\$//' "$1.d"); do
        [ -e "$file" ] && [ ! "$file" -nt "$1.started" ] || return 0
    done
    return 1
}
build() { # build <source> <program> <precision>
    local from quick; from=$(now)
    touch "$2.started"
    case $3 in cpu*) quick=-O1 ;; float64) quick=-Ofc=min ;; *) quick=-Ofc=mid ;; esac  # mid slows float64's kernels
    compile "$1" "$2" "$3" $quick -MMD -MF "$2.d" >"$2.log" 2>&1 || { echo "FAILED  ${2##*/}: build"; cat "$2.log"; rm -f "$2"; return 1; }
    since "$from" >"$2.built"
}
run() { # run <program>
    local from ok=1; from=$(now)
    "$1" >"$1.log" 2>&1 || ok=0
    seconds=$(since "$from")
    [ $ok = 0 ] || return 0
    echo "FAILED  ${1##*/}, ran $seconds s"
    cat "$1.log"
    if grep -q 'out of memory' "$1.log"; then
        echo "        The GPU's memory is full. Other programs' share of it:"
        nvidia-smi --query-compute-apps=used_memory,pid,name --format=csv,noheader
    fi
    return 1
}
one() { # one <source>: builds what is stale of its programs, then runs them
    local name program precision precisions build builds=() seconds
    name=$(echo "${1%.cu}" | tr / -) precisions=$(sed -n '1,3s|^// precision: ||p' "$1")
    if [ -n "$CPU" ]; then
        case $1:$precisions in
            core/* | *cpu*) ;;
            *) echo "skipped $name: for the GPU only"; return ;;
        esac
        case $precisions in *float64*) precisions="cpu64 cpu" ;; *) precisions=cpu ;; esac
    fi
    for precision in ${precisions:=bf16}; do
        program=build/tests/$name-$precision
        echo 0 >"$program.built"
        if stale "$program"; then hold 3 build "$1" "$program" "$precision" & builds+=($!); fi
    done
    for build in "${builds[@]}"; do wait "$build" || return 1; done
    for precision in $precisions; do
        program=build/tests/$name-$precision
        hold 4 run "$program" || return 1
        echo "ok      $name $precision, built $(cat "$program.built") s, ran $seconds s: $(tail -n 1 "$program.log")"
        [ "${seconds%.*}" -lt 2 ] || echo "$program" >>"$slow"
    done
}

from=$(now) pids=() status=0 slow=build/tests/slow.$$  # its own list, as a run with --cpu may go on beside it
for dir in "${dirs[@]}"; do
    for source in "$dir"/tests/*_test.cu; do
        [ -e "$source" ] || continue
        one "$source" &
        pids+=($!)
    done
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
busy() { # with others' work
    if [ -n "$CPU" ]; then awk -v cpus="$(nproc)" '{ exit !($1 > cpus) }' /proc/loadavg
    else nvidia-smi pmon -c 1 -s u | awk '$4 + 0 > 10 { busy = 1 } END { exit !busy }'; fi
}
for program in $(cat "$slow" 2>/dev/null); do
    # Alone now, as the others can double its time. Once a build is enough: the time follows from that
    [ "$program" -nt "$program.alone" ] || continue
    if busy; then echo "warning ${program##*/} ran for over 2 s, but the machine is busy"; continue; fi
    run "$program" || { status=1; continue; }
    if [ "${seconds%.*}" = 0 ]; then echo "$seconds" >"$program.alone"
    else echo "FAILED  ${program##*/} ran $seconds s alone, at most 1"; status=1; fi
done
rm -f "$slow"
echo "$(since "$from") s in all"
exit $status
