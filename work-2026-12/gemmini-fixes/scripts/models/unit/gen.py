"""gen.py: a small module.main with SmolVLA's bf16 patch embedding and an odd-sized masked softmax, plus NumPy references."""
import numpy as np
r = np.random.default_rng(7); D = "/scratch2/loren/iree-sota-work/models/unit/"
img = r.normal(size=(1, 3, 64, 64)).astype(np.float32); raw = (img.view(np.uint32) >> 16).astype(np.uint16)
img = (raw.astype(np.uint32) << 16).view(np.float32); w = r.normal(size=(768, 3, 16, 16)).astype(np.float32) * .05
s = r.normal(size=(3, 91, 91)).astype(np.float32) * 3; s[:, :, 60:] = np.where(r.random((3, 91, 31)) < .5, -3.4028235e38, s[:, :, 60:]); s = s.astype(np.float32)
raw.tofile(D + "img.bin"); s.tofile(D + "s.bin")
p = img.reshape(1, 3, 4, 16, 4, 16).transpose(0, 2, 4, 1, 3, 5).reshape(16, 768).astype(np.float64) @ w.reshape(768, 768).T
p.T.reshape(1, 768, 4, 4).astype(np.float32).tofile(D + "r0.bin")
e = np.exp(s.astype(np.float64) - s.max(-1, keepdims=True)); (e / e.sum(-1, keepdims=True)).astype(np.float32).tofile(D + "r1.bin")
C, S, V = "tensor<1x768x4x4xf32>", "tensor<3x91x91xf32>", "tensor<1x3x64x64xbf16>"
open(D + "unit.mlir", "w").write(f'''util.global private @w = dense<"0x{w.tobytes().hex().upper()}"> : tensor<768x3x16x16xf32>
func.func @main(%i: {V}, %s: {S}) -> ({C}, {S}) {{
  %w = util.global.load @w : tensor<768x3x16x16xf32>
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<1x3x64x64xf32>
  %f = linalg.generic {{indexing_maps = [affine_map<(a,b,c,d)->(a,b,c,d)>, affine_map<(a,b,c,d)->(a,b,c,d)>], iterator_types = ["parallel","parallel","parallel","parallel"]}} ins(%i : {V}) outs(%e : tensor<1x3x64x64xf32>) {{
  ^bb0(%x: bf16, %o: f32):
    %y = arith.extf %x : bf16 to f32
    linalg.yield %y : f32
  }} -> tensor<1x3x64x64xf32>
  %c0 = tensor.empty() : {C}
  %c1 = linalg.fill ins(%z : f32) outs(%c0 : {C}) -> {C}
  %c = linalg.conv_2d_nchw_fchw {{strides = dense<16> : tensor<2xi64>}} ins(%f, %w : tensor<1x3x64x64xf32>, tensor<768x3x16x16xf32>) outs(%c1 : {C}) -> {C}
  %t = tensor.empty() : {S}
  %r = linalg.softmax dimension(2) ins(%s : {S}) outs(%t : {S}) -> {S}
  return %c, %r : {C}, {S}
}}''')
