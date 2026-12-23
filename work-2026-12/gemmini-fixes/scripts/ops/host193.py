"""Compile each f32 op program for this x86 host, run it, and compare with the PyTorch golden values."""
import json, re, subprocess, sys, os, concurrent.futures as cf
import numpy as np
W = "/scratch2/loren/iree-sota-work"; S = "/scratch2/loren/prob-merlin-stuff/backend-verify-author"; O = f"{W}/cov/host"
env = dict(os.environ, LD_LIBRARY_PATH=f"{W}/cbuild/lib")
DT = {"float32": ("f32", "<f4"), "float64": ("f64", "<f8"), "int64": ("i64", "<i8"), "int32": ("i32", "<i4"), "int8": ("i8", "i1"), "uint8": ("i8", "u1"), "bool": ("i1", "?"), "int16": ("i16", "<i2")}
def leaves(x):
    if isinstance(x, dict):
        if x.get("kind") == "tensor": yield x
        else:
            for k in ("args", "items", "kwargs"):
                if k in x: yield from leaves(x[k])
    elif isinstance(x, list):
        for y in x: yield from leaves(y)
def fix(v): return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}.get(str(v).lower().replace("infinity", "inf"), v) if isinstance(v, str) else v
def deep(v): return [deep(x) for x in v] if isinstance(v, list) else fix(v)
def flat(v): return [y for x in v for y in flat(x)] if isinstance(v, list) else [fix(v)]
def one(e):
    n = e["n"]; d = f"{O}/{n}"; os.makedirs(d, exist_ok=True); c = f"{S}/canon193/{n}"
    try:
        r = subprocess.run([f"{W}/cbuild/tools/iree-compile", f"{c}/capsule.linalg.mlir", "--iree-hal-target-device=local", "--iree-hal-local-target-device-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=host", "-o", f"{d}/m.vmfb"], capture_output=True, text=True, env=env, timeout=100)
        if r.returncode: return n, e["overload"], "compile", (r.stderr.split("error:") + [""])[1][:120]
        req = json.load(open(f"{c}/request.json")); args = []
        for k, t in enumerate(leaves(req["arguments"])):
            ty, npd = DT[t["dtype"]]; a = np.array(deep(t["values"]), dtype=npd).reshape(t["shape"]); np.save(f"{d}/in{k}.npy", a); args.append(f"--input=@{d}/in{k}.npy")
        g = json.load(open(f"{c}/golden.json")); ft = re.search(r"function_type = \(.*?\) -> (.*?)}>", open(f"{c}/capsule.linalg.mlir").read()).group(1)
        nr = ft.count("tensor<") if ft.startswith("(") else 1
        if nr == 1 and not (isinstance(g, list) and len(g) == 1 and np.array(deep(g[0]), dtype="O").ndim == ft.count("x") and ft.count("x")): g = [g]
        outs = [f"--output=@{d}/out{k}.npy" for k in range(len(g))]
        r = subprocess.run([f"{W}/cbuild/tools/iree-run-module", f"--module={d}/m.vmfb", "--device=local-sync", "--function=forward", *args, *outs], capture_output=True, text=True, env=env, timeout=60)
        if r.returncode: return n, e["overload"], "run", r.stderr.strip().splitlines()[0][-150:] if r.stderr.strip() else f"rc {r.returncode}"
        for k, w in enumerate(g):
            a = np.load(f"{d}/out{k}.npy").astype("f8").ravel(); w = np.array(flat(w), dtype="f8")
            if a.size != w.size or not np.allclose(a, w, rtol=1e-3, atol=1e-3, equal_nan=True): return n, e["overload"], "wrong", f"out{k} size {a.size}/{w.size} maxdiff {np.nanmax(abs(a - w)) if a.size == w.size and a.size else '-'}"
        return n, e["overload"], "pass", ""
    except Exception as x: return n, e["overload"], "harness", repr(x)[:150]
E = json.load(open(f"{S}/canon193.json"))
with cf.ThreadPoolExecutor(12) as p: R = list(p.map(one, E))
import collections; print(collections.Counter(r[2] for r in R))
with open(f"{W}/cov/host193.csv", "w") as f: f.writelines(",".join(str(x).replace(",", ";").replace("\n", " ") for x in r) + "\n" for r in R)
for r in R:
    if r[2] != "pass": print(*[str(x)[:110] for x in r])
