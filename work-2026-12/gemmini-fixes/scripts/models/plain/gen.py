"""gen.py: int8 3x3 convolutions with and without a bias and a division, plus NumPy references."""
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/plain/"; r = np.random.default_rng(5)
H, C, F = 16, 16, 32
x = r.integers(-100, 100, (1, H + 2, H + 2, C), np.int8); x.tofile(D + "x.bin")
w = r.integers(-90, 90, (3, 3, C, F), np.int8); b = r.integers(-5000, 5000, F, np.int32)
win = np.lib.stride_tricks.sliding_window_view(x[0].astype(np.int64), (3, 3), (0, 1)).transpose(0, 1, 3, 4, 2)
acc = np.tensordot(win, w.astype(np.int64), 3) + b
f = np.float32
q = np.clip(np.rint(acc.astype(f) * f(.25) / f(400)), -128, 127).astype(np.int8)
relu, relu6 = np.maximum(q, 0), np.clip(q, 0, 48)
resc = np.clip(np.rint(np.maximum(q.astype(f) * f(.05), 0) / f(.03)), -128, 127).astype(np.int8)
i8 = lambda s: "    %c = arith.constant 0 : i8\n    %d = arith.constant 48 : i8\n    %t = arith.constant 3 : i8\n" + s + "    linalg.yield %1 : i8"
# name: (reference, clip low, clip high, i32 op before the requantization, body of a following i8 generic)
fl = lambda op, k=.05: i8(f"    %k = arith.constant 0.05 : f32\n    %k2 = arith.constant {k} : f32\n    %z = arith.constant 0.0 : f32\n    %lo = arith.constant -128.0 : f32\n    %hi = arith.constant 127.0 : f32\n    %2 = arith.sitofp %a : i8 to f32\n    %3 = arith.mulf %2, %k : f32\n" + op + "    %5 = arith.divf %4, %k2 : f32\n    %6 = math.roundeven %5 : f32\n    %7 = arith.addf %6, %z : f32\n    %8 = arith.maximumf %7, %lo : f32\n    %9 = arith.minimumf %8, %hi : f32\n    %1 = arith.fptosi %9 : f32 to i8\n")
fmax, fcmp = "    %4 = arith.maximumf %3, %z : f32\n", "    %p = arith.cmpf ugt, %3, %z : f32\n    %4 = arith.select %p, %3, %z : f32\n"
sel = lambda pred, t, e: i8(f"    %p = arith.cmpi {pred}, %a, %c : i8\n    %1 = arith.select %p, {t}, {e} : i8\n")
nb = lambda v: np.clip(np.rint(v), -128, 127).astype(np.int8)
raw = acc - b
q0, qm, q0m = nb(raw.astype(f) * f(.25) / f(400)), nb(acc.astype(f) * f(.000625)), nb(raw.astype(f) * f(.000625))
rl = i8("    %1 = arith.maxsi %a, %c : i8\n")
cases = {"plain": (q, -128, 127, "", None), "nobias": (q0, -128, 127, "nobias", None), "nobias_relu": (np.maximum(q0, 0), -128, 127, "nobias", rl), "mul": (qm, -128, 127, "mul", None), "mul_relu": (np.maximum(qm, 0), -128, 127, "mul", rl), "nobias_mul": (q0m, -128, 127, "nobias mul", None), "nobias_leaky": (np.where(q0 > 0, q0, q0 >> 3).astype(np.int8), -128, 127, "nobias", i8("    %p = arith.cmpi sgt, %a, %c : i8\n    %s = arith.shrsi %a, %t : i8\n    %1 = arith.select %p, %a, %s : i8\n"))}
T = lambda e: f"tensor<1x{H}x{H}x{F}x{e}>"
I = "affine_map<(a,b,c,d)->(a,b,c,d)>"; P = 'iterator_types = ["parallel","parallel","parallel","parallel"]'
def gen(n, body, ins, args, tout, extra=""):
    return f'''  %e_{n} = tensor.empty() : {T(tout)}
  %{n} = linalg.generic {{indexing_maps = [{I}, {extra}{I}], {P}}} ins({ins}) outs(%e_{n} : {T(tout)}) {{
  ^bb0({args}, %o: {tout}):
{body}
  }} -> {T(tout)}
'''
out = f'''func.func @main(%x: tensor<1x{H+2}x{H+2}x{C}xi8>) -> ({", ".join(T("i8") for _ in cases)}) {{
  %zero = arith.constant 0 : i32
  %bias = arith.constant dense<{b.tolist()}> : tensor<{F}xi32>
  %w0 = arith.constant dense<"0x{w.tobytes().hex().upper()}"> : tensor<3x3x{C}x{F}xi8>
'''
for n, (_, lo, hi, pre, tail) in cases.items():
    out += f'''  %i_{n} = util.optimization_barrier %x : tensor<1x{H+2}x{H+2}x{C}xi8>
  %c0_{n} = tensor.empty() : {T("i32")}
  %c1_{n} = linalg.fill ins(%zero : i32) outs(%c0_{n} : {T("i32")}) -> {T("i32")}
  %c_{n} = linalg.conv_2d_nhwc_hwcf {{strides = dense<1> : tensor<2xi64>}} ins(%i_{n}, %w0 : tensor<1x{H+2}x{H+2}x{C}xi8>, tensor<3x3x{C}x{F}xi8>) outs(%c1_{n} : {T("i32")}) -> {T("i32")}
'''
    if "nobias" not in pre: out += gen("s_" + n, "    %1 = arith.addi %a, %b : i32\n    linalg.yield %1 : i32", f"%c_{n}, %bias : {T('i32')}, tensor<{F}xi32>", "%a: i32, %b: i32", "i32", "affine_map<(a,b,c,d)->(d)>, ")
    body0 = "    %a1 = arith.addi %a, %b : i32\n" if pre == "merged" else None
    first = body0 or "    %z0 = arith.constant 0 : i32\n    %a1 = arith.maxsi %a, %z0 : i32\n" if pre == "max" else ""
    out += gen("q_" + n, first + f'''    %2 = arith.sitofp %a{"1" if pre == "max" else ""} : i32 to f32
    %k = arith.constant 0.25 : f32
    %l = arith.constant 400.0 : f32
{"    %n = arith.constant 0.000625 : f32" + chr(10) + "    %3 = arith.mulf %2, %n : f32" if "mul" in pre else "    %m = arith.mulf %2, %k : f32" + chr(10) + "    %3 = arith.divf %m, %l : f32"}
    %4 = math.roundeven %3 : f32
    %zp = arith.constant 0.0 : f32
    %5 = arith.addf %4, %zp : f32
    %lo = arith.constant {lo}.0 : f32
    %hi = arith.constant {hi}.0 : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8''', *((f"%c_{n}, %bias : {T('i32')}, tensor<{F}xi32>", "%a: i32, %b: i32", "i8", "affine_map<(a,b,c,d)->(d)>, ") if pre == "merged" else (f"%{'c' if 'nobias' in pre else 's'}_{n} : {T('i32')}", "%a: i32", "i8")))
    if tail == "SEP":
        out += gen("d_" + n, "    %k = arith.constant 0.05 : f32\n    %1 = arith.sitofp %a : i8 to f32\n    %2 = arith.mulf %1, %k : f32\n    linalg.yield %2 : f32", f"%q_{n} : {T('i8')}", "%a: i8", "f32")
        out += gen("p_" + n, "    %k = arith.constant 0.0 : f32\n    %1 = arith.cmpf ugt, %a, %k : f32\n    %2 = arith.select %1, %a, %k : f32\n    linalg.yield %2 : f32", f"%d_{n} : {T('f32')}", "%a: f32", "f32")
        out += gen("r_" + n, "    %k = arith.constant 0.05 : f32\n    %z = arith.constant 0.0 : f32\n    %lo = arith.constant -128.0 : f32\n    %hi = arith.constant 127.0 : f32\n    %5 = arith.divf %a, %k : f32\n    %6 = math.roundeven %5 : f32\n    %7 = arith.addf %6, %z : f32\n    %8 = arith.maximumf %7, %lo : f32\n    %9 = arith.minimumf %8, %hi : f32\n    %1 = arith.fptosi %9 : f32 to i8\n    linalg.yield %1 : i8", f"%p_{n} : {T('f32')}", "%a: f32", "i8")
    elif tail: out += gen("r_" + n, tail, f"%q_{n} : {T('i8')}", "%a: i8", "i8")
out += "  return " + ", ".join(("%r_" if v[4] else "%q_") + n for n, v in cases.items()) + " : " + ", ".join(T("i8") for _ in cases) + "\n}\n"
open(D + "unit.mlir", "w").write(out)
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
for i, v in enumerate(cases.values()): v[0].tofile(D + f"r{i}.bin")
open(D + "want.txt", "w").write("\n".join(f"{n} {fnv(v[0])}" for n, v in cases.items()) + "\n")
