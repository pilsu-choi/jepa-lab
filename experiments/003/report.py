"""Validate EXP-003 events and report paired velocity scores with sample SD."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

SEEDS = range(20, 25)
KINDS = ("mlp", "cnn")
TASKS = ("random", "jepa", "supervised")
GROUPS = ["raw-pixels"] + [f"{k}-{t}" for k in KINDS for t in TASKS]


def load(path):
    events = iter(map(json.loads, path.read_text().splitlines()))
    env = next(events)
    assert env["status"] == "env"
    samples, files, rows = set(), set(), {}
    for seed in SEEDS:
        check = next(events)
        assert check["status"] == "checked" and check["seed"] == seed
        samples.update(check["splits"])
        inputs = set()
        weights = {k: set() for k in KINDS}
        for group in GROUPS:
            name = f"{seed}-{group}"
            assert next(events) == dict(status="start", name=name)
            r = next(events)
            assert r["status"] == "done" and r["name"] == name and r["seed"] == seed
            assert group == r["kind"] + "-" + r["task"]
            for field in ["linear", "nonlinear"] + (["direct"] if group.endswith("supervised") else []):
                assert math.isfinite(r[field]) and r[field] <= 1
            if r["kind"] in KINDS:
                weights[r["kind"]].add(r["init_hash"])
            if r["task"] in ("supervised", "jepa"):
                inputs.add(r["train_hash"])
            files.add(r["sha256"])
            rows[seed, group] = r
        assert all(len(s) == 1 and None not in s for s in [inputs, *weights.values()])
    assert next(events, None) is None and len(samples) == 10 and len(files) == 35
    return rows


def report(rows):
    print("seconds", sum(r["seconds"] for r in rows.values()))

    def series(key):
        group, field = key.split("/")
        return [rows[s, group][field] for s in SEEDS]

    def show(key, ref=None):
        vals = series(key)
        if ref:
            vals = [a-b for a, b in zip(vals, series(ref))]
        print(key, "-" + ref if ref else "", *(f"{v:.6f}" for v in vals),
              f"| {mean(vals):.6f} ± {stdev(vals):.6f}", sum(v > 0 for v in vals))

    for group in GROUPS:
        for field in ("linear", "nonlinear", "direct"):
            if field in rows[20, group]:
                show(group + "/" + field)
    for task in TASKS:
        show(f"cnn-{task}/linear", f"mlp-{task}/linear")
    for k in KINDS:
        show(f"{k}-jepa/nonlinear", f"{k}-jepa/linear")
        show(f"{k}-supervised/linear", f"{k}-jepa/linear")
        show(f"{k}-jepa/linear", f"{k}-random/linear")
        show(f"{k}-jepa/nonlinear", f"{k}-random/nonlinear")


if __name__ == "__main__":
    report(load(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("events.jsonl")))
