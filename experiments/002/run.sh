#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-check}
[[ "$mode" == check || "$mode" == train ]] || exit 2
git diff --quiet HEAD -- train.py run.sh || exit 1
commit=$(git rev-parse HEAD)
out=$(mktemp -d "./$mode-XXXXXXXX")
echo "$out" >&2
ssh -T -o BatchMode=yes pgx "docker run --rm -i --network none --gpus all nvcr.io/nvidia/pytorch:26.09-py3 timeout 1800 python - $commit $mode" < train.py |
    grep --line-buffered '^{' | tee "$out/events.jsonl"
