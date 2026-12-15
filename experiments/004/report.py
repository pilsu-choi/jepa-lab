import json
import math
import statistics as stats
from pathlib import Path
import sys

events = iter(map(json.loads, (Path(sys.argv[1]) if len(sys.argv)>1 else
                             Path(__file__).with_name("events.jsonl")).read_text().splitlines()))
assert next(events)["status"] == "env"
rows, hashes = {}, set()
seeds = range(20, 25)
sizes = [512, 2048, 8192]
tasks = ["random", "jepa", "supervised"]
for s in seeds:
    data = next(events)
    assert data["status"] == "data" and data["seed"] == s
    hashes.update(data["hashes"])
    for t in tasks:
        for n in sizes:
            r = next(events)
            assert (r["status"], r["seed"], r["task"], r["pairs"]) == ("done", s, t, n)
            assert set(r["dev"]) == {"channel", "global"}
            assert r["selected"] == max(r["dev"], key=r["dev"].get)
            assert all(math.isfinite(v) and v <= 1 for v in (r["r2"], *r["dev"].values()))
            rows[s,t,n] = r["r2"]
end = next(events)
assert end["status"] == "end" and next(events,None) is None and len(hashes) == 15
print(end)


def describe(name, values):
    print(name, *(f"{x:.6f}" for x in values), "|", stats.mean(values), stats.stdev(values))


gaps = {}
for n in sizes:
    for t in tasks:
        describe((n,t), [rows[s,t,n] for s in seeds])
    gaps[n] = [rows[s,"random",n]-rows[s,"jepa",n] for s in seeds]
    describe((n,"gap"), gaps[n])
describe("shrink", [a-b for a,b in zip(gaps[2048], gaps[8192])])
