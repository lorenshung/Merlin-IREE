"""gen.py: int8 convolutions with shapes Gemmini's conv loop may reject, plus NumPy references."""
import sys
import numpy as np
D = "/scratch2/loren/iree-sota-work/models/shapes/"; r = np.random.default_rng(5)
N, C, F = 36, 16, 32
x = r.integers(-100, 100, (N, N, C), np.int8); x.tofile(D + "x.bin")
w = r.integers(-90, 90, (3, 3, C, F), np.int8)
w5 = r.integers(-60, 60, (3, 5, C, F), np.int8)
cases = {"square": (1, 1, 1, 1), "uneven": (1, 2, 1, 1), "dilated": (1, 1, 2, 2), "pixelbias": (1, 1, 1, 1), "stride2": (2, 2, 1, 1), "kernel3x5": (1, 1, 1, 1)}
if "sliced" in sys.argv: cases["sliced"] = (1, 1, 1, 1)
H = 16; refs = []
hexof = lambda a: "0x" + a.tobytes().hex().upper()
out = f'''func.func @main(%x: tensor<{N}x{N}x{C}xi8>) -> ({", ".join([f"tensor<{H}x{H}x{F}xi8>"] * len(cases))}) {{
  %z = arith.constant 0 : i32
  %w = arith.constant dense<"{hexof(w)}"> : tensor<3x3x{C}x{F}xi8>
  %w5 = arith.constant dense<"{hexof(w5)}"> : tensor<3x5x{C}x{F}xi8>
  %k = arith.constant 0.25 : f32
  %l = arith.constant 400.0 : f32
  %zero = arith.constant 0.0 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %e = tensor.empty() : tensor<{H}x{H}x{F}xi32>
  %init = linalg.fill ins(%z : i32) outs(%e : tensor<{H}x{H}x{F}xi32>) -> tensor<{H}x{H}x{F}xi32>
  %e8 = tensor.empty() : tensor<{H}x{H}x{F}xi8>
'''
for n, (sh, sw, dh, dw) in cases.items():
    px = n == "pixelbias"
    b = r.integers(-5000, 5000, (H, H, F) if px else (F,), np.int32)
    kw, wn = (5, w5) if n == "kernel3x5" else (3, w)
    acc = np.zeros((H, H, F), np.int64) + b
    for i in range(3):
        for j in range(kw):
            acc += x[i * dh::sh, j * dw::sw][:H, :H].astype(np.int64) @ wn[i, j].astype(np.int64)
    q = np.rint(acc.astype(np.float32) * np.float32(.25) / np.float32(400))
    refs.append((n, np.clip(q, -128, 127).astype(np.int8)))
    bt = f"tensor<{H}x{H}x{F}xi32>" if px else f"tensor<{F}xi32>"
    IN, BH, BW = f"tensor<{N}x{N}x{C}xi8>", (H - 1) * sh + 2 * dh + 1, (H - 1) * sw + (kw - 1) * dw + 1
    out += f'''  %b_{n} = arith.constant dense<"{hexof(b)}"> : {bt}
  %i_{n} = util.optimization_barrier %x : {IN}
  %t_{n} = tensor.extract_slice %i_{n}[0, 0, 0] [{BH}, {BW}, {C}] [1, 1, 1] : {IN} to tensor<{BH}x{BW}x{C}xi8>
  %s_{n} = {"tensor.cast" if n == "sliced" else "util.optimization_barrier"} %t_{n} : tensor<{BH}x{BW}x{C}xi8>{f" to tensor<{BH}x{BW}x{C}xi8>" if n == "sliced" else ""}
  %c_{n} = linalg.generic {{indexing_maps = [affine_map<(a,b,c,d,e,f)->(a*{sh}+d*{dh},b*{sw}+e*{dw},f)>, affine_map<(a,b,c,d,e,f)->(d,e,f,c)>, affine_map<(a,b,c,d,e,f)->(a,b,c)>], iterator_types = ["parallel","parallel","parallel","reduction","reduction","reduction"]}} ins(%s_{n}, %w{"5" if kw == 5 else ""} : tensor<{BH}x{BW}x{C}xi8>, tensor<3x{kw}x{C}x{F}xi8>) outs(%init : tensor<{H}x{H}x{F}xi32>) {{
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  }} -> tensor<{H}x{H}x{F}xi32>
  %r_{n} = linalg.generic {{indexing_maps = [affine_map<(a,b,c)->(a,b,c)>, affine_map<(a,b,c)->({"a,b,c" if px else "c"})>, affine_map<(a,b,c)->(a,b,c)>], iterator_types = ["parallel","parallel","parallel"]}} ins(%c_{n}, %b_{n} : tensor<{H}x{H}x{F}xi32>, {bt}) outs(%e8 : tensor<{H}x{H}x{F}xi8>) {{
  ^bb0(%a: i32, %b: i32, %o: i8):
    %0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %k : f32
    %3 = arith.divf %2, %l : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zero : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  }} -> tensor<{H}x{H}x{F}xi8>
'''
out += "  return " + ", ".join(f"%r_{n}" for n in cases) + " : " + ", ".join([f"tensor<{H}x{H}x{F}xi8>"] * len(cases)) + "\n}\n"
open(D + "unit.mlir", "w").write(out)
def fnv(v):
    h = 1469598103934665603
    for c in v.tobytes(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return f"{h:016x}"
for i, (n, v) in enumerate(refs): v.tofile(D + f"r{i}.bin")
open(D + "want.txt", "w").write("".join(f"{n} {fnv(v)}\n" for n, v in refs))
