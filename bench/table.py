#!/usr/bin/env python3
"""Markdown tables from run.py's process.json and go test's inproc.txt.

usage: table.py process.json inproc.txt [summary|rows]
Ratios are DXC's time divided by ours: above 1 means faster than DXC; a time within 5% of DXC's is a tie.
"""
import json, re, statistics, sys, collections

proc = json.load(open(sys.argv[1]))
mode = sys.argv[3] if len(sys.argv) > 3 else "summary"

# the benchmark names flatten '/' to '_', so rows are matched on the flattened file name
flat = collections.defaultdict(list)
for line in open(sys.argv[2]):
    m = re.match(r"BenchmarkCorpusSPIRV/(\S+)/(\w+)-\d+\s+\d+\s+([\d.]+) ns/op\s+(\d+) B/op\s+(\d+) allocs/op", line)
    if m:
        flat[(m.group(1), m.group(2))].append((float(m.group(3)), int(m.group(4)), int(m.group(5))))

rows = []
for r in proc["rows"]:
    if not (r["dxc_median"] and r["ours_median"]):
        rows.append(dict(r, ok=False)); continue
    k = (r["file"].replace("/", "_"), r["entry"])
    ip = flat.get(k)
    rows.append(dict(r, ok=True, ratio=r["dxc_median"] / r["ours_median"],
                     ip_ms=statistics.median(x[0] for x in ip) / 1e6 if ip else None,
                     allocs=ip[0][2] if ip else None, bytes=ip[0][1] if ip else None))

def group(r):
    g = r["file"].split("/")[0]
    return {"2d": "2D renderer", "3d": "3D (PBR set)", "compute": "compute"}.get(g, "language features and types")

def geo(xs): return statistics.geometric_mean(xs)

def fmt_ratio(x): return f"{x:.2f}× faster" if x >= 1 else f"{1/x:.2f}× slower"

ok = [r for r in rows if r["ok"]]
if mode == "summary":
    print("| Group | Entry points | Process: DXC median | Process: ours median | Time vs DXC (geometric mean) | Fastest | Slowest | Slower than DXC | In process: median time | Allocations (median) |")
    print("|---|--:|--:|--:|---|---|---|--:|--:|--:|")
    gs = collections.OrderedDict()
    for r in ok: gs.setdefault(group(r), []).append(r)
    gs["All"] = ok
    for g, rs in gs.items():
        q = [r["ratio"] for r in rs]
        slower = sum(1 for x in q if x < 0.95)
        ips = [r["ip_ms"] for r in rs if r["ip_ms"]]
        al = [r["allocs"] for r in rs if r["allocs"]]
        print(f"| {g} | {len(rs)} | {statistics.median(r['dxc_median'] for r in rs):.2f} ms | {statistics.median(r['ours_median'] for r in rs):.2f} ms | {fmt_ratio(geo(q))} | {fmt_ratio(max(q))} | {fmt_ratio(min(q))} | {slower} | {statistics.median(ips):.2f} ms | {int(statistics.median(al)):,} |")
else:
    print("| Entry point | DXC | ours | vs DXC | in process | allocs | DXC words | our words |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        name = f"`{r['file']}` {r['entry']}"
        if not r["ok"]:
            print(f"| {name} | | | not compiled | | | | |"); continue
        print(f"| {name} | {r['dxc_median']:.2f} ms | {r['ours_median']:.2f} ms | {fmt_ratio(r['ratio'])} | {r['ip_ms']:.2f} ms | {r['allocs']:,} | {r['dxc_words']} | {r['ours_words']} |")
