"""ops.py OUTDIR: elementwise, sum and pool kernels in int8, as a small case (sm_) and a large one (lg_)."""
import os, sys
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W + "/src")
import numpy as np
import gen_kernels as g

src = open(W + "/../cov/gen57.py").read().split("S = (16, 16)")[0]
ns = {}; argv = sys.argv[:]; sys.argv = ["", ""]; exec(src, ns); sys.argv = argv
text57 = open(W + "/../cov/gen57.py").read()
exec("def reduce" + text57.split("def reduce")[1].split("def pool")[0], ns)
eltwise, reduce = ns["eltwise"], ns["reduce"]

sat = lambda v: np.clip(v, -128, 127)
CLAMP = """    %lo = arith.constant -128 : i32
    %hi = arith.constant 127 : i32
    %m0 = arith.maxsi %s, %lo : i32
    %m1 = arith.minsi %m0, %hi : i32
    %r = arith.trunci %m1 : i32 to i8"""
c = lambda v: f"    %c = arith.constant {v} : i32\n"
HALF = """    %f = arith.sitofp %x0 : i32 to f32
    %h = arith.constant 5.0e-01 : f32
    %q = arith.mulf %f, %h : f32
    %n = math.roundeven %q : f32
    %r = arith.fptosi %n : f32 to i8"""
ELT = {
    "add": (2, "    %s = arith.addi %x0, %x1 : i32\n" + CLAMP, "i8", lambda a, b: sat(a + b)),
    "sub": (2, "    %s = arith.subi %x0, %x1 : i32\n" + CLAMP, "i8", lambda a, b: sat(a - b)),
    "neg": (1, c(0) + "    %s = arith.subi %c, %x0 : i32\n" + CLAMP, "i8", lambda a: sat(-a)),
    "relu": (1, c(0) + "    %s = arith.maxsi %x0, %c : i32\n    %r = arith.trunci %s : i32 to i8", "i8", lambda a: np.maximum(a, 0)),
    "half": (1, HALF, "i8", lambda a: np.rint(a * 0.5).astype(np.int64)),
    "addc_i32": (1, c(3) + "    %r = arith.addi %x0, %c : i32", "i32", lambda a: a + 3),
    "mulc_i32": (1, c(2) + "    %r = arith.muli %x0, %c : i32", "i32", lambda a: a * 2),
    "neg_i32": (1, c(0) + "    %r = arith.subi %c, %x0 : i32", "i32", lambda a: -a),
    "sub_i32": (2, "    %r = arith.subi %x0, %x1 : i32", "i32", lambda a, b: a - b),
    "widen_i32": (1, c(0) + "    %r = arith.addi %x0, %c : i32", "i32", lambda a: a),
}
seed = 2000


def add(name, shapes, mlir, out, ref, work):
    global seed
    ins = []
    for s in shapes:
        seed += 1; ins.append((seed | g.FULL_RANGE, list(s), "i8"))
    mlir = "\n" + mlir.replace("@forward", "@" + name)
    g.case(name, "O", "op", ins, [list(out)], "i8->i8", work, mlir, lambda: [ref(*[g.mk(s, sh, "i8") for s, sh, _ in ins])])


def build():
    for size, shape in (("sm", (16, 16)), ("odd", (7, 37)), ("lg", (56, 56, 256))):
        for k, (n, body, ot, f) in ELT.items():
            if size == "odd" and k not in ("add", "sub", "addc_i32"): continue
            add(f"{size}_{k}", [shape] * n, eltwise(["a", "b"][:n], shape, body, ot), shape, f, int(np.prod(shape)))
    P, R = "parallel", "reduction"
    for size, (h, w) in (("sm", (16, 16)), ("lg", (3136, 256))):
        add(f"{size}_sum0", [(h, w)], reduce((h, w), (w,), 2, ["d0", "d1"], ["d1"], [R, P]), (w,), lambda a: a.sum(0), h * w)
        add(f"{size}_sum1", [(w, h)], reduce((w, h), (w,), 2, ["d0", "d1"], ["d0"], [P, R]), (w,), lambda a: a.sum(1), h * w)
        add(f"{size}_sumall", [(h, w)], reduce((h, w), (1,), 3, ["d1", "d2"], ["d0"], [P, R, R]), (1,), lambda a: a.sum().reshape(1), h * w)
    add("lg_gap_7x7x2048", [(1, 7, 7, 2048)], reduce((1, 7, 7, 2048), (1, 2048), 4, ["d0", "d1", "d2", "d3"], ["d0", "d3"], [P, R, R, P]),
        (1, 2048), lambda a: a.sum((1, 2)), 49 * 2048)
    for n, ch, s in (("sm", 16, 8), ("lg", 128, 14)):
        ish = (1, ch, s, 2, s, 2)
        add(f"{n}_avgpool2x2", [ish], reduce(ish, (1, ch, s, s), 6, ["d0", "d1", "d2", "d4", "d3", "d5"], ["d0", "d1", "d2", "d3"], [P] * 4 + [R] * 2, 4),
            (1, ch, s, s), lambda a: np.rint(a.sum((3, 5)) * 0.25).astype(np.int64), ch * s * s * 4)


g.build_cases = build
g.main()
