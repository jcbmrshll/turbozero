#!/bin/bash
# Run the checks CI runs: ruff (lint and format), pyright and the tests. Run it before
# opening a pull request.
#
#   ./check.sh           everything
#   ./check.sh --quick   leave out the tests
#
# The checks run at the same time and every failure is reported. Exits 0 only if all pass.
cd "$(dirname "$0")" || exit 1

quick=
case "${1-}" in
    "") ;;
    --quick) quick=1 ;;
    -h | --help) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "usage: ./check.sh [--quick]" >&2; exit 2 ;;
esac

# --locked: fail if uv.lock is out of date, as CI does. --inexact: a plain `uv sync` would
# remove the GPU build of jax that ./install.sh adds.
if ! uv sync --locked --inexact --quiet; then
    echo "FAILED: uv sync --locked. Nothing was checked."
    exit 1
fi

logs=$(mktemp -d "${TMPDIR:-/tmp}/turbozero-check.XXXXXX") || exit 1
names=() pids=() failed=()

start() { # start <name> <command...>: run it in the background, output to its log
    local name=$1
    shift
    uv run --no-sync "$@" >"$logs/$name.log" 2>&1 &
    names+=("$name")
    pids+=($!)
}
# background jobs ignore Ctrl-C
trap 'kill "${pids[@]}" 2>/dev/null; wait; exit 130' INT TERM

start ruff-check ruff check .
start ruff-format ruff format --check .
start pyright pyright
# pyproject.toml caps the tests at 8 worker processes, so they leave room on a shared machine
[ "$quick" ] || start pytest pytest

for i in "${!names[@]}"; do
    name=${names[$i]} log=$logs/${names[$i]}.log
    if wait "${pids[$i]}"; then
        echo "ok      $name: $(tail -n 1 "$log" | sed 's/^=* *//; s/ *=*$//')"
    else
        failed+=("$name")
        echo "FAILED  $name (the end of $log):"
        # without pytest's progress lines
        grep -vE '^[.a-zA-Z]+ +\[ *[0-9]+%\]$' "$log" | tail -n 60 | sed 's/^/    /'
    fi
done

echo
if [ "$quick" ]; then
    echo "NOT RUN: the tests. ./check.sh runs them too, as CI does."
elif grep -q '^SKIPPED' "$logs/pytest.log"; then
    echo "NOT RUN: tests that were skipped:"
    grep '^SKIPPED' "$logs/pytest.log" | sed 's/^SKIPPED/   /'
fi
untracked=$(git ls-files --others --exclude-standard)
if [ "$untracked" ]; then
    echo "Not in git, so CI will not see:"
    echo "$untracked" | head -n 10 | sed 's/^/    /'
fi

if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}. Full output is in $logs"
    exit 1
fi
rm -r "$logs"
echo "All checks that ran passed."
