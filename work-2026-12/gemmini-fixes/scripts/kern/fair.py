"""fair.py OUTDIR: int8 max pools, residual additions that round each operand, and attention's fp32 weights x V."""
import os, sys
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W + "/src")
import numpy as np
import gen_kernels as g
t = g.t
FULL = g.FULL_RANGE
clip = lambda v: np.clip(np.rint(v), -128, 127)


def pool(fn, h, w, c, k, s):
    H, V = (h - k) // s + 1, (w - k) // s + 1
    I, O, K = t([h, w, c], "i8"), t([H, V, c], "i8"), t([k, k], "i8")
    return f"""
  func.func @{fn}(%x: {I}) -> {O} {{
    %low = arith.constant -128 : i8
    %e = tensor.empty() : {O}
    %f = linalg.fill ins(%low : i8) outs(%e : {O}) -> {O}
    %k = tensor.empty() : {K}
    %r = linalg.generic {{indexing_maps = [affine_map<(h,w,c,y,x) -> (h * {s} + y, w * {s} + x, c)>, affine_map<(h,w,c,y,x) -> (y,x)>, affine_map<(h,w,c,y,x) -> (h,w,c)>], iterator_types = ["parallel","parallel","parallel","reduction","reduction"]}} ins(%x, %k : {I}, {K}) outs(%f : {O}) {{
    ^bb0(%i: i8, %j: i8, %a: i8):
      %m = arith.maxsi %a, %i : i8
      linalg.yield %m : i8
    }} -> {O}
    return %r : {O}
  }}""", [H, V, c]


def rsum(fn, shape, a, b, relu):
    T = t(shape, "i8"); n = len(shape); d = ",".join(f"d{i}" for i in range(n)); m = f"affine_map<({d}) -> ({d})>"
    return f"""
  func.func @{fn}(%x: {T}, %y: {T}) -> {T} {{
    %a = arith.constant {a!r} : f32
    %b = arith.constant {b!r} : f32
    %lo = arith.constant {0.0 if relu else -128.0} : f32
    %hi = arith.constant 127.0 : f32
    %e = tensor.empty() : {T}
    %r = linalg.generic {{indexing_maps = [{m}, {m}, {m}], iterator_types = [{",".join(['"parallel"'] * n)}]}} ins(%x, %y : {T}, {T}) outs(%e : {T}) {{
    ^bb0(%i: i8, %j: i8, %o: i8):
      %0 = arith.sitofp %i : i8 to f32
      %1 = arith.mulf %0, %a : f32
      %2 = arith.sitofp %j : i8 to f32
      %3 = arith.mulf %2, %b : f32
      %4 = arith.addf %1, %3 : f32
      %5 = math.roundeven %4 : f32
      %6 = arith.maximumf %5, %lo : f32
      %7 = arith.minimumf %6, %hi : f32
      %8 = arith.fptosi %7 : f32 to i8
      linalg.yield %8 : i8
    }} -> {T}
    return %r : {T}
  }}"""


def rounded(x, y, a, b, relu):
    s = max(1.0, abs(a), abs(b)); f = np.float32
    v = clip(x.astype(f) * f(a / s)) + clip(y.astype(f) * f(b / s))
    return np.maximum(clip(v.astype(f) * f(s)), 0 if relu else -128).astype(np.int64)


def pv(fn, B, M, K, N):
    P, V, O = t([B, M, K], "f32"), t([B, K, N], "f32"), t([B, M, N], "f32")
    m = "affine_map<(b,m,n,k) -> "
    return f"""
  func.func @{fn}(%p: {P}, %v: {V}) -> {O} {{
    %z = arith.constant 0.0 : f32
    %e = tensor.empty() : {O}
    %f = linalg.fill ins(%z : f32) outs(%e : {O}) -> {O}
    %r = linalg.generic {{indexing_maps = [{m}(b,m,k)>, {m}(b,k,n)>, {m}(b,m,n)>], iterator_types = ["parallel","parallel","parallel","reduction"]}} ins(%p, %v : {P}, {V}) outs(%f : {O}) {{
    ^bb0(%x: f32, %y: f32, %a: f32):
      %q = arith.mulf %x, %y : f32
      %s = arith.addf %a, %q : f32
      linalg.yield %s : f32
    }} -> {O}
    return %r : {O}
  }}"""


def build():
    seed = 7000
    for h, w, c, k, s in ((114, 114, 64, 3, 2), (16, 16, 16, 2, 2), (13, 200, 20, 3, 1), (31, 9, 33, 3, 3), (56, 56, 128, 2, 1)):
        seed += 1; name = f"pool_{h}x{w}x{c}_k{k}s{s}"; mlir, out = pool(name, h, w, c, k, s)
        def ref(h=h, w=w, c=c, k=k, s=s, seed=seed):
            x = g.mk(seed | FULL, [h, w, c], "i8")
            v = np.lib.stride_tricks.sliding_window_view(x, (k, k), (0, 1))[::s, ::s]
            return [v.max((3, 4)).astype(np.int64)]
        g.case(name, "P", "pool", [(seed | FULL, [h, w, c], "i8")], [out], "i8->i8", int(np.prod(out)) * k * k, mlir, ref)
    for shape, a, b, relu in (([56, 56, 256], .8, .6, 1), ([14, 14, 1024], 1.3, .7, 1), ([7, 37], .55, 1.1, 0)):
        seed += 2; name = "rsum_" + "x".join(map(str, shape)); i = [(seed | FULL, shape, "i8"), (seed + 1 | FULL, shape, "i8")]
        def ref(i=i, a=a, b=b, relu=relu): return [rounded(g.mk(*i[0]), g.mk(*i[1]), a, b, relu)]
        g.case(name, "R", "sum", i, [shape], "i8->i8", int(np.prod(shape)), rsum(name, shape, a, b, relu), ref)
    i = [(7101, [1, 1024, 1024], "f32"), (7102, [1, 1024, 64], "f32")]
    g.case("pv_f32_1024", "F", "matmul", i, [[1, 1024, 64]], "f32", 1024 * 1024 * 64, pv("pv_f32_1024", 1, 1024, 1024, 64),
           lambda: [(g.mk(*i[0])[0] @ g.mk(*i[1])[0])[None]])


g.build_cases = build
g.main()
