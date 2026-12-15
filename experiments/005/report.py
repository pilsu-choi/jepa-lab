"""Read complete experiment logs and calculate paired summaries."""
import json
import math
import statistics as stats
import sys
from pathlib import Path


def read(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    assert rows[0]["status"] == "env" and rows[-1]["status"] == "end"
    print(rows[0], rows[-1])
    splits = [r for r in rows if r["status"] == "split"]
    assert len(splits) == 5 and len({h for r in splits for h in r["hashes"]}) == 10
    groups = {}
    seeds = [r["seed"] for r in splits]
    assert len(set(seeds)) == 5
    for r in rows:
        if r["status"] != "done":
            continue
        key = (r["name"], r["step"])
        group = groups.setdefault(key, {})
        assert r["seed"] not in group
        assert all(math.isfinite(x) for x in r.values() if isinstance(x, float))
        if "spectrum" in r:
            assert len(r["spectrum"]) == 32 and abs(sum(r["spectrum"])-1) < 1e-6
        group[r["seed"]] = r
    assert groups and all(sorted(g) == seeds for g in groups.values())
    return groups


def diff(a, b, metric="nonlinear"):
    vals = [a[s][metric]-b[s][metric] for s in sorted(a)]
    print(metric, "differences", *(round(x, 6) for x in vals),
          "mean", round(stats.mean(vals), 6), "SD", round(stats.stdev(vals), 6))


if __name__ == "__main__":
    groups = read(sys.argv[1])
    metrics = ["nonlinear", "linear", "position", "rank", "top2", "std", "prediction"]
    print(*metrics)
    for key, g in groups.items():
        print(key, *(round(stats.mean(r[m] for r in g.values()), 6)
                      for m in metrics if m in next(iter(g.values()))))
    if ("baseline", 0) in groups:
        base = groups["baseline", 0]
        diff(groups["baseline", 300], base)
        for s in base:
            print(s, next((step for (_, step), g in groups.items()
                           if g[s]["nonlinear"] <= base[s]["nonlinear"]/2), None))
    if ("raw", 300) in groups:
        assert set(groups) == {(m, s) for m in ("raw", "zca") for s in (0, 25, 300)}
        diff(groups["zca", 300], groups["raw", 300])
        diff(groups["zca", 300], groups["zca", 0])
    if ("both", 300) in groups:
        names = ("both", "variance", "prediction")
        assert len(groups) == 12
        for step in (0, 25, 300):
            for seed in groups["both", step]:
                rows = [groups[m, step][seed] for m in names]
                assert len({row["inputs"] for row in rows}) == 1
                if step == 0:
                    for metric in metrics:
                        assert len({row[metric] for row in rows}) == 1
        for name in names:
            print(name, "ZCA minus original")
            diff(groups[name+"-zca", 300], groups[name, 300])
        for metric in ("nonlinear", "top2"):
            diff(groups["variance", 25], groups["prediction", 25], metric)
    if ("low", 300) in groups:
        assert len(groups) == 4
        for step in (0, 300):
            print(step, "low minus high")
            low, high = groups["low", step], groups["high", step]
            diff(low, high)
            print("share", [r["share"] for r in low.values()])
