#!/usr/bin/env bash

if [ $# -lt 2 ]; then
    printf 'Usage: %s <git-repo> <target-folder> [<test-exe>]\n' "$0"
    exit 1
fi

if [ $# -eq 3 ]; then
    toktest=$3
else
    toktest="./test-tokenizer-0"
fi

if [ ! -x "$toktest" ]; then
    printf 'Test executable "%s" not found!\n' "$toktest"
    exit 1
fi

repo=$1
folder=$2

if ! command -v git-lfs >/dev/null 2>&1; then
    printf "git-lfs is required to hydrate tokenizer GGUF fixtures.\n" >&2
    exit 1
fi

fresh=false
if [ -d "$folder/.git" ]; then
    git -C "$folder" pull --ff-only || exit 1
else
    git clone -- "$repo" "$folder" || exit 1
    fresh=true
fi

git -C "$folder" lfs pull || exit 1

shopt -s globstar nullglob
for gguf in "$folder"/**/*.gguf; do
    if [ -f "$gguf.inp" ] && [ -f "$gguf.out" ]; then
        if $fresh && [ "$(uname -m)" = s390x ]; then
            echo YES | python3 "$(dirname "$0")/../gguf-py/gguf/scripts/gguf_convert_endian.py" "$gguf" big || exit 1
        fi
        "$toktest" "$gguf" || exit 1
    else
        printf 'Found "%s" without matching inp/out files, ignoring...\n' "$gguf"
    fi
done

