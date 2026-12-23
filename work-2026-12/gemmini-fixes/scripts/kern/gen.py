#!/usr/bin/env python3
"""gen.py OUTDIR [--only a,b]: October int8 set A kernels plus requantized set B, reusing src/gen_kernels.py.

Set B appends the symmetric QDQ epilogue that ResNet-50 uses (sitofp, mulf, divf, roundeven, clamp, fptosi).
Its net scale is 2^-6, so the NumPy reference is exact.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import gen_kernels as g

NET = 2.0 ** -6
t = g.t


def requant(M, N):
    return f"""
    %si = arith.constant 0.0625 : f32
    %so = arith.constant 4.0 : f32
    %zp = arith.constant 0.0 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %qe = tensor.empty() : {t([M,N],'i8')}
    %q = linalg.generic {{indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0,d1)>], iterator_types = ["parallel","parallel"]}}
        ins(%r : {t([M,N],'i32')}) outs(%qe : {t([M,N],'i8')}) {{
    ^bb0(%in: i32, %o: i8):
      %a1 = arith.sitofp %in : i32 to f32
      %b1 = arith.mulf %a1, %si : f32
      %c1 = arith.divf %b1, %so : f32
      %d1 = math.roundeven %c1 : f32
      %e1 = arith.addf %d1, %zp : f32
      %f1 = arith.maximumf %e1, %lo : f32
      %g1 = arith.minimumf %f1, %hi : f32
      %h1 = arith.fptosi %g1 : f32 to i8
      linalg.yield %h1 : i8
    }} -> {t([M,N],'i8')}
    return %q : {t([M,N],'i8')}
  }}"""


def gemm_b(name, M, K, N, seeds):
    body = g.matmul_func(name, M, K, N)
    head, _ = body.split("    return %r")
    head = head.replace(f"-> {t([M,N],'i32')} {{", f"-> {t([M,N],'i8')} {{", 1)
    s1, s2 = seeds
    g.case(name, "B", "gemm", [(s1, [M, K], "i8"), (s2, [K, N], "i8")], [[M, N]], "i8xi8->i8", M * K * N,
           head + requant(M, N).lstrip("\n"),
           lambda: [np.clip(np.rint((g.mk(s1, [M, K], "i8") @ g.mk(s2, [K, N], "i8")) * NET), -128, 127).astype(np.int64)])


def residual(name, M, K, N, seeds):
    """ResNet-50 block tail: conv requantized to i8, then added to the i8 shortcut and requantized again."""
    s1, s2, s3 = seeds
    T8, T32 = t([M, N], "i8"), t([M, N], "i32")
    body = f"""
  func.func @{name}(%a: {t([M,K],'i8')}, %b: {t([K,N],'i8')}, %res: {T8}) -> {T8} {{
    %z = arith.constant 0 : i32
    %si = arith.constant 0.0625 : f32
    %so = arith.constant 4.0 : f32
    %sr = arith.constant 0.5 : f32
    %sm = arith.constant 0.25 : f32
    %sf = arith.constant 0.75 : f32
    %zp = arith.constant 0.0 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %e = tensor.empty() : {T32}
    %f = linalg.fill ins(%z : i32) outs(%e : {T32}) -> {T32}
    %r = linalg.matmul ins(%a, %b : {t([M,K],'i8')}, {t([K,N],'i8')}) outs(%f : {T32}) -> {T32}
    %qe = tensor.empty() : {T8}
    %q = linalg.generic {{indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0,d1)>], iterator_types = ["parallel","parallel"]}}
        ins(%r, %res : {T32}, {T8}) outs(%qe : {T8}) {{
    ^bb0(%in: i32, %rs: i8, %o: i8):
      %a1 = arith.sitofp %in : i32 to f32
      %b1 = arith.mulf %a1, %si : f32
      %c1 = arith.divf %b1, %so : f32
      %d1 = math.roundeven %c1 : f32
      %e1 = arith.addf %d1, %zp : f32
      %f1 = arith.maximumf %e1, %lo : f32
      %g1 = arith.minimumf %f1, %hi : f32
      %h1 = arith.fptosi %g1 : f32 to i8
      %a2 = arith.sitofp %rs : i8 to f32
      %b2 = arith.mulf %a2, %sr : f32
      %a3 = arith.sitofp %h1 : i8 to f32
      %b3 = arith.mulf %a3, %sm : f32
      %s = arith.addf %b3, %b2 : f32
      %c4 = arith.divf %s, %sf : f32
      %d4 = math.roundeven %c4 : f32
      %e4 = arith.addf %d4, %zp : f32
      %f4 = arith.maximumf %e4, %lo : f32
      %g4 = arith.minimumf %f4, %hi : f32
      %h4 = arith.fptosi %g4 : f32 to i8
      linalg.yield %h4 : i8
    }} -> {T8}
    return %q : {T8}
  }}"""
    def ref():
        q = np.clip(np.rint((g.mk(s1, [M, K], "i8") @ g.mk(s2, [K, N], "i8")) * NET), -128, 127)
        s = np.float32(q * 0.25 + g.mk(s3, [M, N], "i8") * 0.5)
        return [np.clip(np.rint(s / np.float32(0.75)), -128, 127).astype(np.int64)]
    g.case(name, "R", "residual", [(s1, [M, K], "i8"), (s2, [K, N], "i8"), (s3, [M, N], "i8")], [[M, N]], "i8xi8->i8", M * K * N, body, ref)


def conv_b(name, H, C, F, stride, relu, seeds, bias=True):
    """Native 3x3 convolution, requantized to i8 with an optional ReLU, as a quantized model spells it (batch 1)."""
    s1, s2 = seeds
    O = H // stride
    X, P, W = t([1, H, H, C], "i8"), t([1, H + 2, H + 2, C], "i8"), t([3, 3, C, F], "i8")
    T32, T8 = t([1, O, O, F], "i32"), t([1, O, O, F], "i8")
    I = "affine_map<(n,h,w,c)->(n,h,w,c)>"
    act = """
      %rc = arith.cmpi sgt, %h1, %c0 : i8
      %h2 = arith.select %rc, %h1, %c0 : i8""" if relu else ""
    ins, maps, arg, add, acc0 = (f"%r, %bias : {T32}, {t([F],'i32')}", f"{I}, affine_map<(n,h,w,c)->(c)>, {I}", ", %b: i32", "%a0 = arith.addi %in, %b : i32", "%a0") if bias \
        else (f"%r : {T32}", f"{I}, {I}", "", "", "%in")
    body = f"""
  func.func @{name}(%x: {X}, %w: {W}) -> {T8} {{
    %c0 = arith.constant 0 : i8
    %z = arith.constant 0 : i32
    %si = arith.constant 0.0625 : f32
    %so = arith.constant 4.0 : f32
    %zp = arith.constant 0.0 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %bias = arith.constant dense<{list(BIAS[:F])}> : {t([F],'i32')}
    %p = tensor.pad %x low[0,1,1,0] high[0,1,1,0] {{
    ^bb0(%i: index, %j: index, %k: index, %l: index):
      tensor.yield %c0 : i8
    }} : {X} to {P}
    %e = tensor.empty() : {T32}
    %f = linalg.fill ins(%z : i32) outs(%e : {T32}) -> {T32}
    %r = linalg.conv_2d_nhwc_hwcf {{strides = dense<{stride}> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}}
        ins(%p, %w : {P}, {W}) outs(%f : {T32}) -> {T32}
    %qe = tensor.empty() : {T8}
    %q = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel","parallel","parallel","parallel"]}}
        ins({ins}) outs(%qe : {T8}) {{
    ^bb0(%in: i32{arg}, %o: i8):
      {add}
      %a1 = arith.sitofp {acc0} : i32 to f32
      %b1 = arith.mulf %a1, %si : f32
      %c1 = arith.divf %b1, %so : f32
      %d1 = math.roundeven %c1 : f32
      %e1 = arith.addf %d1, %zp : f32
      %f1 = arith.maximumf %e1, %lo : f32
      %g1 = arith.minimumf %f1, %hi : f32
      %h1 = arith.fptosi %g1 : f32 to i8{act}
      linalg.yield {"%h2" if relu else "%h1"} : i8
    }} -> {T8}
    return %q : {T8}
  }}"""
    def ref():
        x = np.pad(g.mk(s1, [1, H, H, C], "i8").astype(np.int64), ((0, 0), (1, 1), (1, 1), (0, 0)))[0]
        w = g.mk(s2, [3, 3, C, F], "i8").astype(np.int64)
        acc = np.zeros((O, O, F), np.int64) + (np.array(BIAS[:F]) if bias else 0)
        for i in range(3):
            for j in range(3):
                acc += x[i:i + H:stride, j:j + H:stride] @ w[i, j]
        q = np.clip(np.rint(acc * NET), -128, 127).astype(np.int64)
        return [np.maximum(q, 0)[None] if relu else q[None]]
    g.case(name, "B", "conv", [(s1, [1, H, H, C], "i8"), (s2, [3, 3, C, F], "i8")], [[1, O, O, F]], "i8xi8->i8", 9 * C * F * O * O, body, ref)


BIAS = [int(v) for v in np.random.default_rng(7).integers(-20000, 20000, 1024)]
october = g.build_cases


def build():
    october()
    a = {c["name"]: c for c in g.CASES}
    g.CASES[:] = [c for c in g.CASES if not c["dtype"].endswith("f32") and c["name"] != "mm_gu_pair"]
    for n in ("gemm_512_512_512", "gemm_12544_256_64", "gemm_12544_64_256", "gemm_3136_512_128", "gemm_3136_128_512",
              "gemm_784_256_1024", "mm_down", "mm_gu", "mm_o"):
        c = a[n]
        (s1, (M, K), _), (s2, (_, N), _) = c["inputs"]
        gemm_b(n + "_B", M, K, N, (s1, s2))

    gemm_b("fc7_49_512_2048_B", 49, 512, 2048, (901, 902))
    gemm_b("sq7_49_2048_512_B", 49, 2048, 512, (903, 904))
    gemm_b("odd_196_256_1000_B", 196, 256, 1000, (905, 906))
    residual("res_3136_64_256", 3136, 64, 256, (911, 912, 913))
    residual("res_784_128_512", 784, 128, 512, (914, 915, 916))
    residual("res_196_256_1024", 196, 256, 1024, (917, 918, 919))
    residual("res_49_512_2048", 49, 512, 2048, (920, 921, 922))

    if os.environ.get("NATIVE_CONV"):
        conv_b("nconv_56_64_B", 56, 64, 64, 1, False, (931, 932))
        conv_b("nconv_56_64_relu_B", 56, 64, 64, 1, True, (931, 932))
        conv_b("nconv_28_128_relu_B", 28, 128, 128, 1, True, (933, 934))
        conv_b("nconv_14_256_relu_B", 14, 256, 256, 1, True, (935, 936))
        conv_b("nconv_56_128_s2_relu_B", 56, 128, 128, 2, True, (937, 938))
        conv_b("nconv_28_128_nobias_B", 28, 128, 128, 1, False, (939, 940), bias=False)


g.build_cases = build
g.main()
