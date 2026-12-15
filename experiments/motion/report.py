"""Validate paired conditions before aggregating across independent encoder seeds."""
from pathlib import Path
import math
import json
import statistics as st
import sys

NAMES = ("baseline","weighted","vicreg","sigreg","sadl")
MODES = ("residual","paired","shuffle","difference","split","masked")
SEEDS = range(50,55)


def load(path):
    env,*rows,end = map(json.loads,Path(path).read_text().splitlines())
    assert env["status"]=="env" and end["status"]=="end"
    exp = env["experiment"]
    print(exp,env["commit"][:7],end["seconds"])
    groups, shared = {}, {}
    for r in rows:
        assert r["status"]=="done"
        assert all(math.isfinite(v) for v in r.values() if isinstance(v,float))
        key = r.get("env","train"), r["name"], r["mode"]
        s = r["seed"]
        g = groups.setdefault(key,{})
        assert s not in g
        g[s] = r
        family = key[-1] in MODES[4:]
        if exp == "019-021":
            assert shared.setdefault(s,r["inputs"]) == r["inputs"]
            assert shared.setdefault((s,family),r["initial"]) == r["initial"]
        else:
            assert r["fit"] != r["test"]
            assert shared.setdefault((key[0],s),(r["fit"],r["test"])) == (r["fit"],r["test"])
            assert shared.setdefault((key[0],s,key[1],family),r["hold3"]) == r["hold3"]
    expected = {"019-021":{"train"}, "022":{"constant"}, "022b":{"constant"},
                "023":{"free","acceleration","gravity","wall","wall_free"}}[exp]
    assert set(groups) == {(e,n,m) for e in expected for n in NAMES for m in MODES}
    assert all(sorted(g)==list(SEEDS) for g in groups.values())
    if exp=="019-021":
        assert len({r["sha256"] for r in rows}) == 150
    if exp=="023":
        for s in SEEDS:
            assert shared["free",s] == shared["acceleration",s] == shared["gravity",s]
            assert shared["wall",s] == shared["wall_free",s]
    return groups


def report(groups):
    for env in sorted({k[0] for k in groups}-{"train"}):
        print(env,*MODES)
        for n in NAMES:
            def series(m, field="pred3"):
                return [groups[env,n,m][s][field] for s in SEEDS]
            print(n, *(f"{st.mean(series(m)):.4f}" for m in MODES))
            if env == "constant":
                for field in ("pred1","hold3","branch3"):
                    print(field, *(f"{st.mean(series(m,field)):.4f}" for m in MODES))
            if env == "constant":
                for m in ("residual","shuffle"):
                    print("paired branch wins vs",m,sum(x>y for x,y in zip(
                        series("paired","branch3"),series(m,"branch3"))))
            if "center3" in groups[env,n,"paired"][50]:
                for field in ("center3","motion3"):
                    d = [x-y for x,y in zip(series("paired",field),series("residual",field))]
                    print("paired-residual",field, st.mean(d),sum(x<0 for x in d))
            for m in ("split","paired"):
                gain = [h-p for h,p in zip(series(m,"hold3"),series(m))]
                print(m, "hold gain", st.mean(gain), sum(x>0 for x in gain))
            if env in ("gravity","acceleration","wall"):
                ref = groups["wall_free" if env=="wall" else "free",n,"split"]
                diff = [v-ref[s]["pred3"] for s,v in zip(SEEDS,series("split"))]
                print("split vs free", st.mean(diff), sum(x>0 for x in diff))
            for a,b in (("shuffle","paired"),("residual","paired"),
                        ("residual","difference"),("masked","split")):
                d = [x-y for x,y in zip(series(a),series(b))]
                print(a,b,f"{st.mean(d):+.5f} ± {st.stdev(d):.5f}",sum(v>0 for v in d))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(load(p))
