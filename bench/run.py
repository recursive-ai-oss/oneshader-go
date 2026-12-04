#!/usr/bin/env python3
"""Compile-time rows against DXC: one process per entry point, DXC and the oneshader command side by side.

usage: run.py --dxc PATH --oneshader PATH [--spirv-val PATH] [--rounds N] [--filter SUBSTR] [--out FILE.json]

Every row of entries.tsv (corpus file, stage, entry point, extra flags) is compiled to SPIR-V for Vulkan 1.2 by
both compilers at their default optimisation, as a separate process, with the blob written to disk. Rounds
interleave the two tools row by row so a drift in machine speed hits both alike. The result per row is the
median wall-clock time of the rounds, the first (cold) run, output size in words, and whether spirv-val accepts
each output. Standard library only.
"""
import argparse, json, os, shutil, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")


def rows():
    for line in open(os.path.join(HERE, "entries.tsv")):
        p = line.rstrip("\n").split("\t")
        if len(p) == 4:
            yield p[0], p[1], p[2], p[3].split()


def cmds(a, file, stage, entry, flags, out):
    prof = f"{stage}_6_6"
    common = ["-spirv", "-fspv-target-env=vulkan1.2", "-T", prof, "-E", entry, *flags, "-Fo", out, file]
    return {"dxc": [a.dxc, *common], "ours": [a.oneshader, *common]}


def run(cmd, cwd):
    t = time.perf_counter_ns()
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (time.perf_counter_ns() - t) / 1e6, p.returncode, p.stderr.decode(errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dxc", required=True)
    ap.add_argument("--oneshader", required=True)
    ap.add_argument("--spirv-val")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--filter", default="")
    ap.add_argument("--out", default="bench-result.json")
    a = ap.parse_args()
    a.dxc, a.oneshader = os.path.abspath(a.dxc), os.path.abspath(a.oneshader)
    a.spirv_val = a.spirv_val and os.path.abspath(a.spirv_val)
    a.out = os.path.abspath(a.out)
    work = tempfile.mkdtemp(prefix="osbench")
    # A fresh copy of the corpus, so the first run of each row reads files the page cache has not seen this run.
    corpus = os.path.join(work, "corpus")
    shutil.copytree(CORPUS, corpus)
    sel = [r for r in rows() if a.filter in r[0] + "/" + r[2]]
    res = {}
    for file, stage, entry, flags in sel:
        key = f"{file}:{entry}"
        res[key] = {"file": file, "stage": stage, "entry": entry, "dxc": [], "ours": [], "valid": {}}
    for rnd in range(a.rounds):
        for file, stage, entry, flags in sel:
            key = f"{file}:{entry}"
            cwd = os.path.join(corpus, os.path.dirname(file))
            for tool in ("dxc", "ours"):
                out = os.path.join(work, f"{tool}.spv")
                if os.path.exists(out):
                    os.remove(out)
                c = cmds(a, os.path.basename(file), stage, entry, flags, out)[tool]
                ms, rc, err = run(c, cwd)
                r = res[key]
                if rc != 0:
                    r.setdefault("fail", {})[tool] = err.strip()[:300]
                    continue
                r[tool].append(ms)
                if rnd == 0:
                    r[tool + "_words"] = os.path.getsize(out) // 4
                    if a.spirv_val:
                        v = subprocess.run([a.spirv_val, "--target-env", "vulkan1.2", out], capture_output=True)
                        r["valid"][tool] = v.returncode == 0 or v.stderr.decode(errors="replace")[:200]
    for r in res.values():
        for tool in ("dxc", "ours"):
            t = r[tool]
            r[tool + "_cold"] = t[0] if t else None
            r[tool + "_median"] = statistics.median(t) if t else None
    json.dump({"rounds": a.rounds, "rows": list(res.values())}, open(a.out, "w"), indent=1)
    shutil.rmtree(work)
    ok = [r for r in res.values() if r["dxc_median"] and r["ours_median"]]
    print(f"{len(ok)} of {len(res)} rows measured; failures:",
          {k: v["fail"] for k, v in res.items() if "fail" in v})


if __name__ == "__main__":
    sys.exit(main())
