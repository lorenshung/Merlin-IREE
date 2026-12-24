"""gen.py: additions of two scaled i8 values, each over all 65,536 pairs, plus NumPy references."""
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/sums/"; f = np.float32; N = 256
i = np.random.default_rng(6).permutation(N * N); x = np.stack([i >> 8, i & 255]).astype(np.uint8).view(np.int8).reshape(2, N, N)
row = np.arange(N, dtype=np.uint8).view(np.int8); X = np.concatenate([x, np.broadcast_to(np.arange(N, dtype=np.uint8).view(np.int8)[:, None], (1, N, N)), np.broadcast_to(row, (1, N, N))]); X.tofile(D + "x.bin")
# name: (scale a, scale b, scale out, zero point, low, high, form)
S = {"same": (.5, .25, .75, 0, -128, 127, ""), "real": (.0213, .0347, .0291, 0, -128, 127, ""), "real2": (.1171, .0042, .0633, 0, -128, 127, ""), "relu": (.0213, .0347, .0291, 0, 0, 127, ""),
     "zp": (.0213, .0347, .0291, -17, -128, 127, ""), "clip": (.0213, .0347, .0291, 5, -40, 90, ""), "mul": (.0513, .0347, None, 0, -128, 127, ""), "broadcast": (.0213, .0347, .0291, 0, -128, 127, "b"), "qdq": (.0213, .0347, .0291, 0, -128, 127, "bq"), "ties": (.5, .25, 1., 0, -128, 127, "")}
T = lambda e: f"tensor<{N}x{N}x{e}>"; I = "affine_map<(a,b)->(a,b)>"; J = "affine_map<(a,b)->(b)>"; P = 'iterator_types = ["parallel", "parallel"]'
k = lambda v: np.format_float_positional(f(v), unique=True, trim='0'); R = f"tensor<{N}xi8>"; XT = f"tensor<4x{N}x{N}xi8>"
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
out = f"func.func @main(%x: {XT}) -> ({', '.join(T('i8') for _ in S)}) {{\n"; want = []
for j, (n, (sa, sb, so, zp, lo, hi, form)) in enumerate(S.items()):
    a, b = (X[2], X[3]) if form else (X[0], X[1]); v = a.astype(f) * f(sa) + b.astype(f) * f(sb)
    y = np.clip(np.rint(v / f(so) if so else v) + zp, lo, hi).astype(np.int8); y.tofile(D + f"r{j}.bin"); want.append(f"{n} {fnv(y)}")
    out += f"  %i_{n} = util.optimization_barrier %x : {XT}\n  %u_{n} = tensor.extract_slice %i_{n}[{2 if form else 0}, 0, 0] [1, {N}, {N}] [1, 1, 1] : {XT} to {T('i8')}\n"
    out += f"  %v_{n} = tensor.extract_slice %i_{n}[3, 0, 0] [1, 1, {N}] [1, 1, 1] : {XT} to {R}\n" if form else f"  %v_{n} = tensor.extract_slice %i_{n}[1, 0, 0] [1, {N}, {N}] [1, 1, 1] : {XT} to {T('i8')}\n"
    bt, bm = (R, J) if form else (T("i8"), I); ops = f"%u_{n}, %v_{n} : {T('i8')}, {bt}"; args = "%a: i8, %b: i8"
    body = f"    %sa = arith.constant {k(sa)} : f32\n    %sb = arith.constant {k(sb)} : f32\n    %1 = arith.sitofp %a : i8 to f32\n    %2 = arith.sitofp %b : i8 to f32\n    %3 = arith.mulf %1, %sa : f32\n    %4 = arith.mulf %2, %sb : f32\n"
    if "q" in form:
        for s, src, t, m in (("p", "u", T("i8"), I), ("q", "v", R, "affine_map<(a)->(a)>")):
            g = t.replace("i8", "f32"); out += f'''  %e{s}_{n} = tensor.empty() : {g}
  %{s}_{n} = linalg.generic {{indexing_maps = [{m}, {m}], iterator_types = [{'"parallel"' if s == "q" else '"parallel", "parallel"'}]}} ins(%{src}_{n} : {t}) outs(%e{s}_{n} : {g}) {{
  ^bb0(%a: i8, %o: f32):
    %k = arith.constant {k(sa if s == "p" else sb)} : f32
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.mulf %1, %k : f32
    linalg.yield %2 : f32
  }} -> {g}
'''
        ops = f"%p_{n}, %q_{n} : {T('f32')}, {bt.replace('i8', 'f32')}"; args = "%3: f32, %4: f32"; body = ""
    out += f'''  %o_{n} = tensor.empty() : {T("i8")}
  %r_{n} = linalg.generic {{indexing_maps = [{I}, {bm}, {I}], {P}}} ins({ops}) outs(%o_{n} : {T("i8")}) {{
  ^bb0({args}, %o: i8):
{body}    %5 = arith.addf %3, %4 : f32
''' + (f"    %so = arith.constant {k(so)} : f32\n    %6 = arith.divf %5, %so : f32\n" if so else "") + f'''    %7 = math.roundeven {"%6" if so else "%5"} : f32
    %zp = arith.constant {k(zp)} : f32
    %lo = arith.constant {k(lo)} : f32
    %hi = arith.constant {k(hi)} : f32
    %8 = arith.addf %7, %zp : f32
    %9 = arith.maximumf %8, %lo : f32
    %10 = arith.minimumf %9, %hi : f32
    %11 = arith.fptosi %10 : f32 to i8
    linalg.yield %11 : i8
  }} -> {T("i8")}
'''
out += "  return " + ", ".join("%r_" + n for n in S) + " : " + ", ".join(T("i8") for _ in S) + "\n}\n"
open(D + "unit.mlir", "w").write(out); open(D + "want.txt", "w").write("\n".join(want) + "\n")
