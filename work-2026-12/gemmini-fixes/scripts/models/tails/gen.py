"""gen.py: biased int8 3x3 convolutions with different int8 endings, plus NumPy references."""
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/tails/"; r = np.random.default_rng(3)
H, C, F = 16, 16, 32
x = r.integers(-100, 100, (1, H + 2, H + 2, C), np.int8); x.tofile(D + "x.bin")
w = r.integers(-90, 90, (3, 3, C, F), np.int8); b = r.integers(-5000, 5000, F, np.int32)
win = np.lib.stride_tricks.sliding_window_view(x[0].astype(np.int64), (3, 3), (0, 1)).transpose(0, 1, 3, 4, 2)
acc = np.tensordot(win, w.astype(np.int64), 3) + b
f = np.float32
def rq(v, z=0, div=True):
    y = v.astype(f) * f(0.25) / f(400.0) if div else v.astype(f) * f(0.000625)
    return np.clip(np.rint(y) + f(z), -128, 127).astype(np.int8)
q = rq(acc)
cases = {"plain": q, "relu": np.maximum(q, 0), "mulonly": rq(acc, div=False), "zeropoint": rq(acc, 3), "clamp": np.minimum(np.maximum(q, 0), 48), "leaky": np.where(q > 0, q, q >> 3).astype(np.int8), "shortcut": np.clip(np.rint((q.astype(f) * f(.5) + x[0, :H, :H, :1].astype(f) * f(.25)) / f(.75)), -128, 127).astype(np.int8)}
cases["qdqadd"] = cases["shortcut"]
T = lambda e: f"tensor<1x{H}x{H}x{F}x{e}>"
I = "affine_map<(a,b,c,d)->(a,b,c,d)>"; P = 'iterator_types = ["parallel","parallel","parallel","parallel"]'
def gen(n, body, ins, tin, tout, extra=""):
    return f'''  %e_{n} = tensor.empty() : {T(tout)}
  %{n} = linalg.generic {{indexing_maps = [{I}, {extra}{I}], {P}}} ins({ins}) outs(%e_{n} : {T(tout)}) {{
  ^bb0(%a: {tin}, {"%b: i32, " if extra else ""}%o: {tout}):
{body}
  }} -> {T(tout)}
'''
out = f'''func.func @main(%x: tensor<1x{H+2}x{H+2}x{C}xi8>) -> ({", ".join(T("i8") for _ in cases)}) {{
  %z = arith.constant 0 : i32
  %bias = arith.constant dense<{b.tolist()}> : tensor<{F}xi32>
'''
def w_const(i):
    v = np.roll(w, 0); return f'  %w{i} = arith.constant dense<"0x{v.tobytes().hex().upper()}"> : tensor<3x3x{C}x{F}xi8>\n'
out += w_const(0)
for n in cases:
    # a distinct input per case keeps the six convolutions from being merged into one
    out += f'''  %i_{n} = util.optimization_barrier %x : tensor<1x{H+2}x{H+2}x{C}xi8>
  %c0_{n} = tensor.empty() : {T("i32")}
  %c1_{n} = linalg.fill ins(%z : i32) outs(%c0_{n} : {T("i32")}) -> {T("i32")}
  %c_{n} = linalg.conv_2d_nhwc_hwcf {{strides = dense<1> : tensor<2xi64>}} ins(%i_{n}, %w0 : tensor<1x{H+2}x{H+2}x{C}xi8>, tensor<3x3x{C}x{F}xi8>) outs(%c1_{n} : {T("i32")}) -> {T("i32")}
'''
    out += gen("s_" + n, "    %1 = arith.addi %a, %b : i32\n    linalg.yield %1 : i32", f"%c_{n}, %bias : {T('i32')}, tensor<{F}xi32>", "i32", "i32", "affine_map<(a,b,c,d)->(d)>, ")
    scale = ("    %k = arith.constant 0.000625 : f32\n    %3 = arith.mulf %2, %k : f32" if n == "mulonly" else
             "    %k = arith.constant 0.25 : f32\n    %l = arith.constant 400.0 : f32\n    %m = arith.mulf %2, %k : f32\n    %3 = arith.divf %m, %l : f32")
    out += gen("q_" + n, f'''    %2 = arith.sitofp %a : i32 to f32
{scale}
    %4 = math.roundeven %3 : f32
    %zp = arith.constant {3.0 if n == "zeropoint" else 0.0} : f32
    %5 = arith.addf %4, %zp : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8''', f"%s_{n} : {T('i32')}", "i32", "i8")
    last = {"relu": "    %c = arith.constant 0 : i8\n    %p = arith.cmpi sgt, %a, %c : i8\n    %1 = arith.select %p, %a, %c : i8",
            "clamp": "    %c = arith.constant 0 : i8\n    %d = arith.constant 48 : i8\n    %p = arith.maxsi %a, %c : i8\n    %1 = arith.minsi %p, %d : i8",
            "leaky": "    %c = arith.constant 0 : i8\n    %d = arith.constant 3 : i8\n    %p = arith.cmpi sgt, %a, %c : i8\n    %s = arith.shrsi %a, %d : i8\n    %1 = arith.select %p, %a, %s : i8"}.get(n)
    if n == "qdqadd":
        dq = lambda o, i, t, k, m: f'''  %e_{o} = tensor.empty() : {t.replace("i8", "f32")}
  %{o} = linalg.generic {{indexing_maps = [{m}, {m}], iterator_types = [{", ".join(['"parallel"'] * (4 if m == I else 2))}]}} ins({i} : {t}) outs(%e_{o} : {t.replace("i8", "f32")}) {{
  ^bb0(%a: i8, %o: f32):
    %k = arith.constant {k} : f32
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.mulf %1, %k : f32
    linalg.yield %2 : f32
  }} -> {t.replace("i8", "f32")}
'''
        out += f'''  %y2 = tensor.extract_slice %x[0, 0, 0, 0] [1, {H}, {H}, 1] [1, 1, 1, 1] : tensor<1x{H+2}x{H+2}x{C}xi8> to tensor<{H}x{H}xi8>
''' + dq("d1", "%q_qdqadd", T("i8"), 0.5, I) + dq("d2", "%y2", f"tensor<{H}x{H}xi8>", 0.25, "affine_map<(a,b)->(a,b)>") + f'''  %e_qa = tensor.empty() : {T("i8")}
  %r_qdqadd = linalg.generic {{indexing_maps = [{I}, affine_map<(a,b,c,d)->(b,c)>, {I}], {P}}} ins(%d1, %d2 : {T("f32")}, tensor<{H}x{H}xf32>) outs(%e_qa : {T("i8")}) {{
  ^bb0(%a: f32, %b: f32, %o: i8):
    %k2 = arith.constant 0.75 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %5 = arith.addf %a, %b : f32
    %6 = arith.divf %5, %k2 : f32
    %7 = math.roundeven %6 : f32
    %8 = arith.maximumf %7, %lo : f32
    %9 = arith.minimumf %8, %hi : f32
    %10 = arith.fptosi %9 : f32 to i8
    linalg.yield %10 : i8
  }} -> {T("i8")}
'''
    if n == "shortcut":
        out += f'''  %y = tensor.extract_slice %x[0, 0, 0, 0] [1, {H}, {H}, 1] [1, 1, 1, 1] : tensor<1x{H+2}x{H+2}x{C}xi8> to tensor<{H}x{H}xi8>
  %e_sc = tensor.empty() : {T("i8")}
  %r_shortcut = linalg.generic {{indexing_maps = [{I}, affine_map<(a,b,c,d)->(b,c)>, {I}], {P}}} ins(%q_shortcut, %y : {T("i8")}, tensor<{H}x{H}xi8>) outs(%e_sc : {T("i8")}) {{
  ^bb0(%a: i8, %b: i8, %o: i8):
    %k0 = arith.constant 0.5 : f32
    %k1 = arith.constant 0.25 : f32
    %k2 = arith.constant 0.75 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.sitofp %b : i8 to f32
    %3 = arith.mulf %1, %k0 : f32
    %4 = arith.mulf %2, %k1 : f32
    %5 = arith.addf %3, %4 : f32
    %6 = arith.divf %5, %k2 : f32
    %7 = math.roundeven %6 : f32
    %8 = arith.maximumf %7, %lo : f32
    %9 = arith.minimumf %8, %hi : f32
    %10 = arith.fptosi %9 : f32 to i8
    linalg.yield %10 : i8
  }} -> {T("i8")}
'''
    out += gen("r_" + n, last + "\n    linalg.yield %1 : i8", f"%q_{n} : {T('i8')}", "i8", "i8") if last else ""
out += "  return " + ", ".join(("%r_" if n in ("relu", "clamp", "leaky", "shortcut", "qdqadd") else "%q_") + n for n in cases) + " : " + ", ".join(T("i8") for _ in cases) + "\n}\n"
open(D + "unit.mlir", "w").write(out)
for i, v in enumerate(cases.values()): v.astype(np.int8).tofile(D + f"r{i}.bin")
print(" ".join(cases))
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
open(D + "want.txt", "w").write("\n".join(f"{n} {fnv(v.astype(np.int8))}" for n, v in cases.items()) + "\n")
