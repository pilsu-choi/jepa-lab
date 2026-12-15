"""Validate complete paired runs, then aggregate heads within encoder families."""
import json
import math
from pathlib import Path
import statistics as st
import sys

NAMES = ("baseline","weighted","vicreg","sigreg","sadl")
GRID = ("0.25","1","2","3","6","adaptive")


def load(path):
    env,*rows,end = map(json.loads,Path(path).read_text().splitlines())
    assert env["status"]=="env" and end["status"]=="end"
    print(env["experiment"],env["commit"][:7],end["seconds"])
    assert env["experiment"] in ("024-026","027-028")
    fresh = env["experiment"]=="027-028"
    labels = {"standard","slow","medium","fast","axes","diagonal"} if fresh else {"standard"}
    seeds = list(range(60,65) if fresh else range(50,55))
    g, shared, enc = {}, {}, set()
    for r in rows:
        s,n = r["seed"],r["name"]
        if r["status"]=="done":
            assert fresh and (s,n) not in enc
            enc.add((s,n))
            pair = r["initial"],r["inputs"]
            assert shared.setdefault(("encoder",s),pair)==pair
            continue
        assert r["status"]=="head" and n in NAMES
        assert [v[0] for v in r["grad"]] == list(range(0,300,10))
        for _,c,m,cos,w in r["grad"]:
            assert math.isfinite(c+m) and c>0 and m>0 and abs(cos)<=1.00001 and .25<=w<=6
        key = (s,n,r["mode"])
        assert key not in g
        g[key]=r
        init = r["initial"],r["inputs"],r["fit"]
        assert shared.setdefault(("head",s),init)==init
        assert set(r["results"])==labels
        for label,d in r["results"].items():
            assert d["test"] != r["fit"]
            assert shared.setdefault((label,s),d["test"])==d["test"]
            assert shared.setdefault((label,s,n),d["hold3"])==d["hold3"]
            for k in (1,2,3):
                assert math.isclose(d[f"pred{k}"]**2,d[f"center{k}"]+d[f"motion{k}"],rel_tol=1e-5)
            assert all(math.isfinite(v) for v in d.values() if isinstance(v,float))
    if fresh:
        assert enc=={(s,n) for s in seeds for n in NAMES}
    modes = ("1","2","3","adaptive") if fresh else GRID
    assert set(g)=={(s,n,m) for s in seeds for n in NAMES for m in modes}
    assert len({r["sha256"] for r in g.values()})==len(g)
    return g,seeds,modes


def report(path):
    g,seeds,modes = load(path)
    def vals(label,n,m,k="pred3"):
        return [g[s,n,m]["results"][label][k] for s in seeds]
    def means(label,m,k="pred3"):
        return st.mean(st.mean(vals(label,n,m,k)) for n in NAMES)
    def delta(a,b):
        d=[x-y for x,y in zip(a,b)]
        return f"{st.mean(d):+.5f}±{st.stdev(d):.5f}({sum(v>0 for v in d)})"
    for label in next(iter(g.values()))["results"]:
        print(label, *modes)
        for k in ("pred3","center3","motion3","branch3","hold3"):
            print(k,*(round(means(label,m,k),5) for m in modes))
        for n in NAMES:
            ref=vals(label,n,"1")
            print(n,*(round(st.mean(vals(label,n,m)),5) for m in modes),
                  "auto vs 1",delta(ref,vals(label,n,"adaptive")))
        if seeds[0]==60:
            for n in (*NAMES,"mean"):
                def by_seed(m,k="pred3"):
                    if n!="mean":
                        return vals(label,n,m,k)
                    return [st.mean(row) for row in zip(*(vals(label,t,m,k) for t in NAMES))]
                print(label,n,"1-2",delta(by_seed("1"),by_seed("2")),
                      "hold-2",delta(by_seed("2","hold3"),by_seed("2")),
                      "1-auto",delta(by_seed("1"),by_seed("adaptive")))
    for n in NAMES:
        for mode in ("1","adaptive"):
            h=[g[s,n,mode]["grad"] for s in seeds]
            print(n,mode,"conflict, cosine, w",*(round(st.mean(st.mean(fn(row) for row in hist)
                  for hist in h),4) for fn in (lambda r:r[3]<0, lambda r:r[3],lambda r:r[4])))
    if seeds[0]==50:
        print("choice",min(GRID[:-1],key=lambda m:(means("standard",m),abs(float(m)-1))))


if __name__=="__main__":
    for path in sys.argv[1:]:
        report(path)
