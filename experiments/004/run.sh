#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
git diff --quiet HEAD -- . ../002/train.py ../003/train.py ../003/events.jsonl || exit 1
commit=$(git rev-parse HEAD)
out=$(mktemp -d ./run-XXXXXXXX)
echo "$out" >&2
git -C ../.. archive "$commit" experiments/{002/train.py,003/train.py,003/events.jsonl,004/probe.py} |
    ssh -T -o BatchMode=yes pgx "set -eu
weights=\$HOME/jepa-lab/runs/003/train-gAMCFOy9
test -d \"\$weights\"
docker run --rm -i --network none --gpus all --user \$(id -u):\$(id -g) -v \"\$weights:/weights:ro\" nvcr.io/nvidia/pytorch:26.09-py3 timeout 1800 sh -ec 'cd /tmp && tar xf - && cp experiments/002/train.py experiments/004/base.py && cp experiments/003/train.py experiments/004/previous.py && python experiments/004/probe.py $commit'" |
    grep --line-buffered '^{' | tee "$out/events.jsonl"
test "$(grep -c '"status": "done"' "$out/events.jsonl")" -eq 45
