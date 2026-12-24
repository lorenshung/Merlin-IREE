"""gen.py: int8 3x3 convolutions whose requantization has a zero point or its own clip bounds, plus NumPy references."""
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/zp/"; r = np.random.default_rng(9); f = np.float32
H, C, F = 16, 16, 32
x = r.integers(-100, 100, (1, H + 2, H + 2, C), np.int8)
x[0, 1:H + 1, 1:H + 1, 15] = np.arange(H * H).reshape(H, H) - 128; x.tofile(D + "x.bin")
w = r.integers(-90, 90, (3, 3, C, F), np.int8); b = r.integers(-5000, 5000, F, np.int32)
one = np.zeros_like(w); one[1, 1, 15] = 1                      # the accumulator is the ramp plus the bias
win = np.lib.stride_tricks.sliding_window_view(x[0].astype(np.int64), (3, 3), (0, 1)).transpose(0, 1, 3, 4, 2)
# name: (weights, bias, scale in, scale out, zero point, low, high, leaky after)
S = {"zp3": (w, b, .25, 400., 3, -128, 127, 0), "zp_m128": (w, b, .25, 100., -128, -128, 127, 0), "zp_127": (w, b, .25, 100., 127, -128, 127, 0),
     "zp10_relu": (w, b, .25, 400., 10, 10, 127, 0), "clip": (w, b, .25, 400., 0, -20, 100, 0), "nobias": (w, None, .0021, None, -17, -128, 127, 0),
     "leaky": (w, b, .25, 400., 3, -128, 127, 1), "tiny_scale": (w, b, .00011, None, -128, -128, 127, 0),
     "sweep_m128": (one, 256 * np.arange(F, dtype=np.int32) + 128, .0325, None, -128, -128, 127, 0),
     "sweep_64": (one, 256 * (np.arange(F, dtype=np.int32) - 24) + 128, .013, .4, 64, -128, 127, 0)}
def ref(W, B, si, so, zp, lo, hi, leaky):
    y = (np.tensordot(win, W.astype(np.int64), 3) + (0 if B is None else B)).astype(f) * f(si)
    q = np.clip(np.rint(y / f(so) if so else y) + zp, lo, hi).astype(np.int8)
    return np.where(q > 0, q, q >> 3).astype(np.int8) if leaky else q
T = lambda e: f"tensor<1x{H}x{H}x{F}x{e}>"; X = f"tensor<1x{H+2}x{H+2}x{C}xi8>"; WT = f"tensor<3x3x{C}x{F}xi8>"
I = "affine_map<(a,b,c,d)->(a,b,c,d)>"; P = 'iterator_types = ["parallel","parallel","parallel","parallel"]'
hexs = lambda a: f'dense<"0x{a.tobytes().hex().upper()}">'
out = f"func.func @main(%x: {X}) -> ({', '.join(T('i8') for _ in S)}) {{\n  %zero = arith.constant 0 : i32\n  %w = arith.constant {hexs(w)} : {WT}\n  %one = arith.constant {hexs(one)} : {WT}\n"
for n, (W, B, si, so, zp, lo, hi, leaky) in S.items():
    ins, args, maps, add = f"%c_{n} : {T('i32')}", "%a: i32", "", "    %s = arith.sitofp %a : i32 to f32\n"
    if B is not None:
        out += f"  %b_{n} = arith.constant {hexs(B.astype(np.int32))} : tensor<{F}xi32>\n"
        ins, args, maps = f"%c_{n}, %b_{n} : {T('i32')}, tensor<{F}xi32>", "%a: i32, %b: i32", "affine_map<(a,b,c,d)->(d)>, "
        add = "    %t = arith.addi %a, %b : i32\n    %s = arith.sitofp %t : i32 to f32\n"
    k = lambda v: repr(float(v)) if "e" not in repr(float(v)) else f"{v:.12f}"
    out += f'''  %i_{n} = util.optimization_barrier %x : {X}
  %e_{n} = tensor.empty() : {T("i32")}
  %f_{n} = linalg.fill ins(%zero : i32) outs(%e_{n} : {T("i32")}) -> {T("i32")}
  %c_{n} = linalg.conv_2d_nhwc_hwcf {{strides = dense<1> : tensor<2xi64>}} ins(%i_{n}, {"%one" if W is one else "%w"} : {X}, {WT}) outs(%f_{n} : {T("i32")}) -> {T("i32")}
  %o_{n} = tensor.empty() : {T("i8")}
  %q_{n} = linalg.generic {{indexing_maps = [{I}, {maps}{I}], {P}}} ins({ins}) outs(%o_{n} : {T("i8")}) {{
  ^bb0({args}, %o: i8):
{add}    %si = arith.constant {k(si)} : f32
    %m = arith.mulf %s, %si : f32
''' + (f"    %so = arith.constant {k(so)} : f32\n    %d = arith.divf %m, %so : f32\n" if so else "") + f'''    %1 = math.roundeven {"%d" if so else "%m"} : f32
    %zp = arith.constant {k(zp)} : f32
    %lo = arith.constant {k(lo)} : f32
    %hi = arith.constant {k(hi)} : f32
    %2 = arith.addf %1, %zp : f32
    %3 = arith.maximumf %2, %lo : f32
    %4 = arith.minimumf %3, %hi : f32
    %5 = arith.fptosi %4 : f32 to i8
    linalg.yield %5 : i8
  }} -> {T("i8")}
'''
    if leaky: out += f'''  %r_{n} = linalg.generic {{indexing_maps = [{I}, {I}], {P}}} ins(%q_{n} : {T("i8")}) outs(%o_{n} : {T("i8")}) {{
  ^bb0(%a: i8, %o: i8):
    %z = arith.constant 0 : i8
    %t = arith.constant 3 : i8
    %p = arith.cmpi sgt, %a, %z : i8
    %s = arith.shrsi %a, %t : i8
    %1 = arith.select %p, %a, %s : i8
    linalg.yield %1 : i8
  }} -> {T("i8")}
'''
out += "  return " + ", ".join(("%r_" if v[-1] else "%q_") + n for n, v in S.items()) + " : " + ", ".join(T("i8") for _ in S) + "\n}\n"
open(D + "unit.mlir", "w").write(out)
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
want = []
for i, (n, v) in enumerate(S.items()):
    y = ref(*v); y.tofile(D + f"r{i}.bin"); want.append(f"{n} {fnv(y)}")
open(D + "want.txt", "w").write("\n".join(want) + "\n")
