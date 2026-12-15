"""Summarize paired metrics. A plus count refers to the displayed difference."""
from pathlib import Path
import json
import math
import statistics as st
import sys


def load(path):
    env, *events, end = map(json.loads, Path(path).read_text().splitlines())
    assert env["status"] == "env" and end["status"] == "end"
    print(env["commit"][:7],end["seconds"])
    groups, splits = {}, {}
    for row in events:
        assert row["status"] == "done"
        k = row["stage"], row["name"] + "/" + row["mode"] if "mode" in row else row["name"]
        g = groups.setdefault(k,{})
        s = row["seed"]
        assert s not in g and all(math.isfinite(x) for x in row.values() if isinstance(x,float))
        g[s] = row
        key = row["stage"], s
        assert splits.setdefault(key,row["hashes"]) == row["hashes"]
    assert len({h for pair in splits.values() for h in pair}) == 2*len(splits)
    return groups


def delta(a,b):
    d = [x-y for x,y in zip(a,b)]
    return f"{st.mean(d):+.4f}±{st.stdev(d):.4f} ({sum(x>0 for x in d)}+)"


def report(groups):
    names = ("baseline","weighted","vicreg","sigreg","sadl")
    assert len(groups) == 20
    for stage,fields,pairs in [
        (14,"pred_mean pred_cov independent_cov current_cov pred_spread","pred_cov-independent_cov"),
        (15,"transfer matched direct hold oracle matched_branch direct_branch","transfer-matched direct-matched hold-matched"),
        (16,"pred1 pred2 pred3 hold1 hold2 hold3 branch1 branch3","hold3-pred3"),
        (17,"raw_xy white_xy decoded_xy raw_dv white_dv decoded_dv","white_dv-raw_dv")]:
        print(stage,fields,pairs)
        for name in names:
            g = groups[stage,name]
            assert sorted(g) == list(range(50,55))
            def vals(field):
                return [g[s][field] for s in sorted(g)]
            print(name, *(f"{st.mean(vals(k)):.4f}" for k in fields.split()),
                  *(delta(vals(a), vals(b)) for a,b in (p.split("-") for p in pairs.split())))



def factorial(groups):
    modes = ("plain", "plain_cov", "delta", "delta_cov")
    assert len(groups) == 20
    assert len({r["sha256"] for g in groups.values() for r in g.values()}) == 100
    for name in ("baseline", "weighted", "vicreg", "sigreg", "sadl"):
        rows = {m:groups[18,name+"/"+m] for m in modes}
        seeds = list(range(50,55))
        for g in rows.values():
            assert sorted(g) == seeds
        for seed in seeds:
            for k in ("initial", "training", "hold3"):
                assert len({g[seed][k] for g in rows.values()}) == 1
        print(name, "pred1 pred3 hold3 branch3 cov_gap ratio")
        def values(mode, key="pred3"):
            return [rows[mode][s][key] for s in seeds]
        for m in modes:
            print(m, *(f"{st.mean(values(m,k)):.4f}" for k in
                        ("pred1","pred3","hold3","branch3","cov_gap","ratio")),
                  "hold gain",delta(values(m,"hold3"),values(m)))
        for a,b in (("delta","delta_cov"), ("plain","delta"), ("plain","plain_cov")):
            print(a,b,delta(values(a),values(b)))
        print("cov gap",delta(values("delta","cov_gap"),values("delta_cov","cov_gap")))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        g = load(path)
        (factorial if next(iter(g))[0] == 18 else report)(g)
