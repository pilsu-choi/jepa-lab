#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-check}
[[ "$mode" == check || "$mode" == train ]] || exit 2
git diff --quiet HEAD -- train.py run.sh ../002/train.py || exit 1
commit=$(git rev-parse HEAD)
out=$(mktemp -d "./$mode-XXXXXXXX")
echo "$out" >&2
{
    git -C ../.. archive --format=tar "$commit" -- experiments/002/train.py experiments/003/train.py
} | ssh -T -o BatchMode=yes pgx "set -eu
umask 077
dir=\$HOME/jepa-lab/runs/003/${out#./}
mkdir -p \"\$(dirname \"\$dir\")\"
mkdir \"\$dir\"
docker run --rm -i --network none --gpus all --user \$(id -u):\$(id -g) -v \"\$dir:/out\" nvcr.io/nvidia/pytorch:26.09-py3 timeout 1800 sh -ec 'cd /tmp && tar xf - && cp experiments/002/train.py experiments/003/base.py && python experiments/003/train.py $commit $mode'" |
    grep --line-buffered '^{' | tee "$out/events.jsonl"
test "$(grep -c '"status": "checked"' "$out/events.jsonl")" -eq 5
if [[ "$mode" == train ]]; then
    test "$(grep -c '"status": "done"' "$out/events.jsonl")" -eq 35
fi
