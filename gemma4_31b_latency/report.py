import json
import math
import sys

with open(sys.argv[1]) as source:
    rows = [json.loads(line) for line in source]
assert [r["index"] for r in rows] == list(range(len(rows)))
measured = [r for r in rows if not r["warmup"]]
valid = [r for r in measured if "error" not in r]
print(f"{len(rows)}/255 attempts, {len(valid)} valid measured, {len(measured)-len(valid)} measured errors")
if len(rows) != 255 or len(valid) != 250:
    sys.exit("Incomplete baseline")
for metric in ("ttft_s", "total_s"):
    values = sorted(r[metric] for r in valid)
    print(metric, {f"p{p}": round(values[math.ceil(p * len(values) / 100)-1], 4)
                   for p in (50, 90, 95, 99, 100)})
