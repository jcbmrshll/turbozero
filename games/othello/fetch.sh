#!/bin/sh
# Fetches what this game keeps elsewhere, for ./install.sh and cloud.py: the network by which the
# endgame solver orders moves (solver_network.h), 11 MB. Checked, and fetched only once.
set -e
from=https://huggingface.co/jcbmrshll/donnager/resolve/2fe9b41c15c07e4ab1bf2770003aec92f60d065c/eval_net.bin
hash=acfe5dfce4b6025f3a32d8b2e36c52fd6e9efafeed8b069b51d905adee572188
to=$HOME/.cache/turbozero/othello/eval_net.bin

right() { [ -f "$1" ] && echo "$hash  $1" | sha256sum --check --status; }
if right "$to"; then exit; fi
mkdir -p "$(dirname "$to")"
part=$to.$$
trap 'rm -f "$part"' EXIT
curl -fsSL --retry 3 -o "$part" "$from"
right "$part" || { echo "$from isn't the file it was" >&2; exit 1; }
mv "$part" "$to"
echo "$to"
