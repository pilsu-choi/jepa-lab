"""Validate a complete experiment 002 log and report paired differences."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

MODES = ("copy", "redraw", "shift")
SEEDS = range(10, 15)


def report(path):
    events = iter(map(json.loads, path.read_text().splitlines()))
    env = next(events)
    assert env["status"] == "environment"
    print(env)
    rows, centers, hashes = [], [], set()
    for seed in SEEDS:
        check = next(events)
        assert check["seed"] == seed and check["status"] == "checked"
        hashes.update(check["split_hashes"])
        centers.append(check["centroid_r2"])
        group = []
        for mode in MODES:
            assert next(events) == dict(status="start", seed=seed, mode=mode)
            row = next(events)
            assert (row["seed"], row["mode"], row["status"]) == (seed, mode, "done")
            for phase in ("initial", "final", "dev"):
                assert all(map(math.isfinite, row[phase].values()))
            group.append(row)
        assert len({r["train_hash"] for r in group}) == 1
        assert all(r["initial"] == group[0]["initial"] for r in group)
        rows.append(group)
    assert next(events, None) is None and len(hashes) == 15
    print("seconds", sum(r["seconds"] for g in rows for r in g))
    print("centroid", mean(centers))
    for phase in ("initial", "final", "dev"):
        for i, mode in enumerate(MODES):
            print(phase, mode, {k: round(mean(g[i][phase][k] for g in rows), 6)
                                for k in rows[0][0][phase]})
    values = [[r["final"]["speed_r2"] for r in g] for g in rows]
    for seed, (a, b, c) in zip(SEEDS, values):
        print(seed, *(f"{v:.7f}" for v in (a, b, c, b-a, c-a, b-c)))
    for i, j in [(1, 0), (2, 0), (1, 2)]:
        d = [v[i]-v[j] for v in values]
        print(MODES[i], "-", MODES[j], mean(d), stdev(d), "positive", sum(x > 0 for x in d))


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("events.jsonl"))
