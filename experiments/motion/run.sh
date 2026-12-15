#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
id=$1
[[ $id =~ ^(019-021|022b?|023)$ ]] || exit 2
git diff --quiet HEAD -- experiments || exit 1
commit=$(git rev-parse HEAD)
out=$(mktemp -d "experiments/motion/run-$id-XXXXXXXX")
echo "$out" >&2
git archive "$commit" experiments/002/train.py experiments/003/train.py experiments/005/{main,transform}.py experiments/007/events.jsonl experiments/geometry experiments/physical experiments/motion |
ssh -T -o BatchMode=yes pgx "set -eu
umask 077
root=\$HOME/jepa-lab/runs
dir=\$root/$id/${out##*/}
mkdir -p \"\$root/$id\"
mkdir \"\$dir\"
docker run --rm -i --network none --gpus all --user \$(id -u):\$(id -g) -v \"\$root:/runs:ro\" -v \"\$dir:/out\" nvcr.io/nvidia/pytorch:26.09-py3 timeout 1800 sh -ec 'cd /tmp && tar xf - && cp experiments/002/train.py base.py && cp experiments/003/train.py previous.py && cp experiments/005/main.py dynamics.py && cp experiments/005/transform.py . && PYTHONPATH=/tmp:/tmp/experiments/geometry:/tmp/experiments/physical python experiments/motion/study.py $commit $id'" |
grep --line-buffered '^{' | tee "$out/events.jsonl"
grep -q '"status": "end"' "$out/events.jsonl"
