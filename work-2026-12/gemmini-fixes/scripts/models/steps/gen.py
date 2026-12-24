"""gen.py: int8 steps on their own, each over every i8 value, plus NumPy references."""
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/steps/"; f = np.float32; N = 8192
x = np.random.default_rng(8).permutation(np.arange(N) % 256).astype(np.uint8).view(np.int8); x.tofile(D + "x.bin")
# name: (scale in, scale out, relu, leaky slope, low, high)
S = {"up": (.05, .03, 0, None, -128, 127), "up_relu": (.05, .03, 1, None, -128, 127), "down": (.011, .0373, 0, None, -128, 127), "down_relu": (.02, .031, 1, None, -128, 127),
     "tiny": (.01, .29, 1, None, -128, 127), "cap": (.05, .05, 1, None, 0, 48), "cap_scaled": (.031, .0236, 1, None, 0, 90), "clip": (.05, .05, 0, None, -60, 60),
     "leaky": (.05, .05, 0, .1, -128, 127), "leaky_scaled": (.05, .037, 0, .01, -128, 127)}
def ref(a, b, relu, leaky, lo, hi):
    y = x.astype(f) * f(a)
    if relu: y = np.maximum(y, 0)
    if leaky: y = np.where(y > 0, y, y * f(leaky))
    return np.clip(np.rint(y / f(b)), lo, hi).astype(np.int8)
T = lambda e: f"tensor<{N}x{e}>"; I = "affine_map<(a)->(a)>"
out = f"func.func @main(%x: {T('i8')}) -> ({', '.join(T('i8') for _ in S)}) {{\n  %z = arith.constant 0.0 : f32\n"
for n, (a, b, relu, leaky, lo, hi) in S.items():
    y = "%m"; act = ""
    if relu: act, y = "    %p = arith.cmpf ugt, %m, %z : f32\n    %r = arith.select %p, %m, %z : f32\n", "%r"
    if leaky: act, y = f"    %k = arith.constant {leaky} : f32\n    %n = arith.mulf %m, %k : f32\n    %p = arith.cmpf ogt, %m, %z : f32\n    %r = arith.select %p, %m, %n : f32\n", "%r"
    out += f'''  %i_{n} = util.optimization_barrier %x : {T("i8")}
  %e_{n} = tensor.empty() : {T("i8")}
  %q_{n} = linalg.generic {{indexing_maps = [{I}, {I}], iterator_types = ["parallel"]}} ins(%i_{n} : {T("i8")}) outs(%e_{n} : {T("i8")}) {{
  ^bb0(%a: i8, %o: i8):
    %si = arith.constant {a} : f32
    %so = arith.constant {b} : f32
    %lo = arith.constant {float(lo)} : f32
    %hi = arith.constant {float(hi)} : f32
    %s = arith.sitofp %a : i8 to f32
    %m = arith.mulf %s, %si : f32
{act}    %d = arith.divf {y}, %so : f32
    %1 = math.roundeven %d : f32
    %2 = arith.maximumf %1, %lo : f32
    %3 = arith.minimumf %2, %hi : f32
    %4 = arith.fptosi %3 : f32 to i8
    linalg.yield %4 : i8
  }} -> {T("i8")}
'''
out += "  return " + ", ".join("%q_" + n for n in S) + " : " + ", ".join(T("i8") for _ in S) + "\n}\n"
open(D + "unit.mlir", "w").write(out)
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
want = []
for i, (n, v) in enumerate(S.items()): y = ref(*v); y.tofile(D + f"r{i}.bin"); want.append(f"{n} {fnv(y)}")
open(D + "want.txt", "w").write("\n".join(want) + "\n")
