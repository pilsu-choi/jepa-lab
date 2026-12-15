import json
import statistics as st
from pathlib import Path

groups = {}
for path in sorted(Path(__file__).with_name("results").glob("seed-*.jsonl")):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 8 and all(r["device"] == "cuda" for r in rows)
    for r in rows:
        key = r["static"], r["step"], r["weight"]
        groups.setdefault(key, []).append(r)
print("static step weight n   rank     std      position_r2    speed_r2")
for key, rows in sorted(groups.items()):
    print(*key, len(rows), end=" ")
    for field in ["rank", "std", "position_r2", "speed_r2"]:
        values = [r[field] for r in rows]
        print(f"{st.mean(values):.3f}±{st.stdev(values) if len(values)>1 else 0:.3f}", end=" ")
    print()
