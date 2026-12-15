"""Validate complete event streams before paired analysis."""
from pathlib import Path
import json
import math
import statistics as stats
import sys


def table(path):
    env, *events, end = map(json.loads, Path(path).read_text().splitlines())
    assert env["status"] == "env" and end["status"] == "end"
    exp = env["exp"]
    names = {"009": "full drop_high drop_low random0 random1 random2",
             "010": "raw pca pca_white zca ridge",
             "011": "baseline weighted",
             "012": "vicreg sigreg sadl",
             "013": "baseline weighted vicreg sigreg sadl"}
    seeds = range(40, 45) if exp in ("009","010") else range(50, 55)
    splits = [e for e in events if e["status"] == "split"]
    assert [e["seed"] for e in splits] == list(seeds)
    assert len({h for e in splits for h in e["hashes"]}) == 10
    groups = {}
    for row in events:
        if row["status"] == "split":
            continue
        assert row["status"] == "done"
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
        g = groups.setdefault(row["name"], {})
        assert row["seed"] not in g
        g[row["seed"]] = row
    if exp == "013b":
        names[exp] = names["013"]
    if exp in names:
        assert set(groups) == set(names[exp].split())
    assert all(sorted(g) == list(seeds) for g in groups.values())
    print(exp, env["commit"][:7], end)
    return exp, groups


def show(name, values):
    print(name, f"{stats.mean(values):.6f} ± {stats.stdev(values):.6f}",
          " ".join(f"{v:.5f}" for v in values))


def report(path):
    exp, groups = table(path)
    def values(name, field="r2"):
        return [r[field] for r in groups[name].values()]

    def delta(a, b, field="r2"):
        show(f"{a}-{b} {field}", [x-y for x,y in zip(values(a,field), values(b,field))])

    for name in groups:
        show(name, values(name))
    if exp == "013b":
        for name in groups:
            for field in ("rmse","adjusted","control","latent_ratio"):
                show(name+" "+field,values(name,field))
            show(name+" gain", [a-b for a,b in zip(values(name,"control"),values(name,"adjusted"))])
    if exp == "013":
        for name in groups:
            for field in ("rmse", "persistence", "truth_static", "target_readout", "branch_r2"):
                show(name+" "+field, values(name,field))
            show(name+" gain", [a-b for a,b in zip(values(name,"persistence"),values(name,"rmse"))])
        delta("baseline","weighted","rmse")
        delta("sigreg","sadl","rmse")
    if exp in ("011", "012"):
        for s in range(50,55):
            assert len({(g[s]["inputs"],g[s]["initial"]) for g in groups.values()}) == 1
        for name in groups:
            for field in ("zca","rank","std"):
                show(name+" "+field, values(name,field))
        a,b = ("weighted","baseline") if exp == "011" else ("sadl","sigreg")
        delta(a,b)
        delta(a,b,"zca")
    if exp == "012":
        _, ref = table(Path(path).with_name("011.jsonl"))
        for s in range(50, 55):
            for field in ("inputs","initial"):
                assert ref["baseline"][s][field] == groups["sigreg"][s][field]
    if exp == "009":
        delta("full","drop_low")
        delta("full","drop_high")
        show("random", list(map(stats.mean, zip(*(values(f"random{i}") for i in range(3))))))
    if exp == "010":
        delta("pca_white","pca")
        delta("zca","raw")
        delta("zca","ridge")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        report(arg)
