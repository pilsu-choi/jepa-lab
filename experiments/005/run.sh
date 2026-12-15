#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
id=${1:-005}
[[ "$id" =~ ^00[57]$ ]] || exit 2
git diff --quiet HEAD -- experiments || exit 1
commit=$(git rev-parse HEAD)
out=$(mktemp -d "experiments/$id/run-XXXXXXXX")
echo "$out" >&2
git archive "$commit" experiments/002/train.py experiments/003/train.py experiments/005/transform.py experiments/005/main.py "experiments/$id/main.py" |
ssh -T -o BatchMode=yes pgx "set -eu
umask 077
dir=\$HOME/jepa-lab/runs/$id/${out##*/}
mkdir -p \"\$(dirname \"\$dir\")\"
mkdir \"\$dir\"
docker run --rm -i --network none --gpus all --user \$(id -u):\$(id -g) -v \"\$dir:/out\" nvcr.io/nvidia/pytorch:26.09-py3 timeout 1800 sh -ec 'cd /tmp && tar xf - && cp experiments/002/train.py base.py && cp experiments/003/train.py previous.py && cp experiments/005/main.py dynamics.py && cp experiments/005/transform.py . && PYTHONPATH=/tmp python experiments/$id/main.py $commit'" |
grep --line-buffered '^{' | tee "$out/events.jsonl"
grep -q '"status": "end"' "$out/events.jsonl"
