"""gen.py: int8 convolutions and matmuls whose accumulator values sit where one combined scale rounds unlike the model, plus NumPy references."""
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/exact/"; f = np.float32; r = np.random.default_rng(4)
H, C, F = 16, 16, 32
x = r.integers(-100, 100, (1, H + 2, H + 2, C), np.int8); x[0, 1:H + 1, 1:H + 1, 15] = np.arange(H * H).reshape(H, H) - 128; x.tofile(D + "x.bin")
def model(a, si, so): return np.rint(a.astype(f) * f(si) / f(so))
def mismatches(si, so):
    n = int(140 * so / si); a = np.arange(-n, n + 1); p = np.clip(model(a, si, so), -128, 127); out = []
    s = f(float(f(si)) / float(f(so))); near = [s]; lo = hi = s
    for _ in range(4): lo, hi = np.nextafter(lo, f(0)), np.nextafter(hi, f(1)); near += [lo, hi]
    return [a[np.clip(np.rint(a.astype(f) * t), -128, 127) != p] for t in near]
def find(fits):  # a scale pair where the net scale is wrong, and a neighbour is right or not
    while True:
        so = r.uniform(.01, .2); si = so * np.exp(r.uniform(np.log(1.5e-4), np.log(9e-4))); si, so = float(f(si)), float(f(so)); m = mismatches(si, so)
        if len(m[0]) and any(len(v) == 0 for v in m) == fits: return si, so, m[0]
near, none, none2 = find(True), find(False), find(False)
gap = (float(f(.05 / 3220.06016)), float(f(.05)), np.zeros(0, int))
# name: (kind, scales, zero point, relu)
S = {"near": ("conv", near, 0, 0), "none": ("conv", none, 0, 0), "none_relu": ("conv", none2, 0, 1), "gap_m128": ("conv", gap, -128, 0), "gap_127": ("conv", gap, 127, 0), "none_zp": ("conv", none, -128, 0),
     "mm_near": ("mm", near, 0, 0), "mm_none": ("mm", none, 0, 0), "mm_none_relu": ("mm", none2, 0, 1), "mm_exact": ("mm", (.25, 400., np.zeros(0, int)), 0, 0),
     "mm_zp": ("mm", none, 3, 0), "mm_zp_nobias": ("mm", (.0325, 1., np.zeros(0, int)), -100, 0),
     "same_shift": ("conv", (float(f(4.67692771e-05)), float(f(.0397338904)), np.zeros(0, int)), -128, 0)}
ramp = np.arange(256) - 128; T = lambda e: f"tensor<256x{F}x{e}>"; I = "affine_map<(a,b)->(a,b)>"
X = f"tensor<1x{H+2}x{H+2}x{C}xi8>"; k = lambda v: f"{np.format_float_positional(f(v), unique=True, trim='0')}"
one = np.zeros((3, 3, C, F), np.int8); one[1, 1, 15] = 1; I32 = "i32"; hexs = lambda a: f'dense<"0x{a.tobytes().hex().upper()}">'
out = f"func.func @main(%x: {X}) -> ({', '.join(T('i8') for _ in S)}) {{\n  %zero = arith.constant 0 : i32\n  %one = arith.constant {hexs(one)} : tensor<3x3x{C}x{F}xi8>\n  %mm = arith.constant {hexs(one[1, 1])} : tensor<{C}x{F}xi8>\n"
want = []
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
for i, (n, (kind, (si, so, bad), zp, relu)) in enumerate(S.items()):
    top = 130 * so / si; B = np.concatenate([bad[:16], np.linspace(-top, top, F)]).astype(np.int64)[:F].astype(np.int32)
    if "nobias" in n: B = np.zeros(F, np.int32)
    y = np.clip(model(ramp[:, None] + B[None], si, so) + zp, -128, 127); y = (np.maximum(y, 0) if relu else y).astype(np.int8)
    y.tofile(D + f"r{i}.bin"); want.append(f"{n} {fnv(y)}")
    out += f"  %b_{n} = arith.constant {hexs(B)} : tensor<{F}xi32>\n  %i_{n} = util.optimization_barrier %x : {X}\n"
    if kind == "conv": shape, maps, loops = f"tensor<1x{H}x{H}x{F}x", "affine_map<(a,b,c,d)->(a,b,c,d)>, affine_map<(a,b,c,d)->(d)>, affine_map<(a,b,c,d)->(a,b,c,d)>", 4
    else: shape, maps, loops = f"tensor<256x{F}x", f"{I}, affine_map<(a,b)->(b)>, {I}", 2
    t = lambda e: shape + e + ">"
    out += f"  %e_{n} = tensor.empty() : {t('i32')}\n  %f_{n} = linalg.fill ins(%zero : i32) outs(%e_{n} : {t('i32')}) -> {t('i32')}\n  %o_{n} = tensor.empty() : {t('i8')}\n"
    if kind == "conv": out += f"  %c_{n} = linalg.conv_2d_nhwc_hwcf ins(%i_{n}, %one : {X}, tensor<3x3x{C}x{F}xi8>) outs(%f_{n} : {t('i32')}) -> {t('i32')}\n"
    else: out += f"  %h_{n} = tensor.extract_slice %i_{n}[0, 1, 1, 0] [1, {H}, {H}, {C}] [1, 1, 1, 1] : {X} to tensor<{H}x{H}x{C}xi8>\n  %l_{n} = tensor.collapse_shape %h_{n} [[0, 1], [2]] : tensor<{H}x{H}x{C}xi8> into tensor<256x{C}xi8>\n  %c_{n} = linalg.matmul ins(%l_{n}, %mm : tensor<256x{C}xi8>, tensor<{C}x{F}xi8>) outs(%f_{n} : {t('i32')}) -> {t('i32')}\n"
    bias = "nobias" not in n
    if not bias: maps = f"{I}, {I}"
    out += f'''  %q_{n} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{", ".join(['"parallel"'] * loops)}]}} ins({f"%c_{n}, %b_{n} : {t(I32)}, tensor<{F}xi32>" if bias else f"%c_{n} : {t(I32)}"}) outs(%o_{n} : {t("i8")}) {{
  ^bb0(%a: i32, {"%b: i32, " if bias else ""}%o: i8):
{"    %t = arith.addi %a, %b : i32" if bias else ""}
    %s = arith.sitofp {"%t" if bias else "%a"} : i32 to f32
    %si = arith.constant {k(si)} : f32
    %so = arith.constant {k(so)} : f32
    %zp = arith.constant {k(zp)} : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %m = arith.mulf %s, %si : f32
    %d = arith.divf %m, %so : f32
    %1 = math.roundeven %d : f32
    %2 = arith.addf %1, %zp : f32
    %3 = arith.maximumf %2, %lo : f32
    %4 = arith.minimumf %3, %hi : f32
    %5 = arith.fptosi %4 : f32 to i8
''' + ("    %z = arith.constant 0 : i8\n    %p = arith.cmpi sgt, %5, %z : i8\n    %6 = arith.select %p, %5, %z : i8\n    linalg.yield %6 : i8\n" if relu else "    linalg.yield %5 : i8\n") + f"  }} -> {t('i8')}\n"
    out += f"  %r_{n} = tensor.collapse_shape %q_{n} [[0, 1, 2], [3]] : {t('i8')} into {T('i8')}\n" if kind == "conv" else ""
out += "  return " + ", ".join(("%r_" if v[0] == "conv" else "%q_") + n for n, v in S.items()) + " : " + ", ".join(T("i8") for _ in S) + "\n}\n"
open(D + "unit.mlir", "w").write(out); open(D + "want.txt", "w").write("\n".join(want) + "\n")
print("scales", *(f"{v[0]/v[1]:.3g}" for v in (near, none, none2)), "mismatching values", *(len(v[2]) for v in (near, none, none2)))
