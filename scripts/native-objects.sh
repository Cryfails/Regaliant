#!/usr/bin/env bash
# Run between boots, using the lead's shared machine lock.
set -euo pipefail
if [ "$#" -ne 5 ]; then
    echo "usage: native-objects.sh <machine_lock.sh> <dsport.exe> <input> <store> <family>" >&2
    exit 2
fi
lock_file=$1
exe=$2
input=$3
store=$4
family=$5

# The frozen executable can resolve a different default from the boot.
cache=
if ! IFS= read -r cache < "$input/boot-cache.txt" || [ -z "$cache" ]; then
    echo "native-objects.sh: capture has no resolved boot cache" >&2
    exit 2
fi

source "$lock_file"
# Finish taking ownership before handling cancellation, so only the owner releases the lock.
cancelled=0
trap 'cancelled=1' HUP INT TERM
if ! (trap '' HUP INT TERM; ml_take a7); then
    exit 1
fi
trap ml_drop EXIT
trap 'exit 1' HUP INT TERM
if ((cancelled)); then
    exit 1
fi
"$exe" --native-objects build "$input" "$store" "$family" --cache "$cache"
"$exe" --native-objects reload "$input" "$store" "$family" --cache "$cache"
