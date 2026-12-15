#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
seed=${1:-0}
[[ "$seed" =~ ^[0-9]+$ ]] || exit 2
mkdir -p results
ssh -T -o BatchMode=yes pgx "docker run --rm -i --network none --gpus all nvcr.io/nvidia/pytorch:26.09-py3 python - --seed $seed" < pilot.py |
    grep '^{' > "results/seed-$seed.jsonl.tmp"
test "$(wc -l < "results/seed-$seed.jsonl.tmp")" -eq 8
mv "results/seed-$seed.jsonl.tmp" "results/seed-$seed.jsonl"
