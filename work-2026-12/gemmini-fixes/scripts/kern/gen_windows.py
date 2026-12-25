"""gen_windows.py: write suite-win, raw i32 convolutions, native int8 convolutions and zero pads of awkward shapes with exact NumPy references."""
import collections, os
import numpy as np
W = '/scratch2/loren/iree-fair/w/kern/suite-win/'
src = open('/scratch2/loren/iree-fair/w/kern/gen_batch.py').read(); exec(src[src.index('def gen(seed, n):'):src.index('C = [')])
def pad(i, o, m):
    f = lambda *d: 'x'.join(map(str, [x for x in d if x])); lead = [0] if m.batch else []
    lo, hi = lead + [m.top, m.left, 0], lead + [m.bottom, m.right, 0]
    ix = ', '.join(f'%i{k}: index' for k in range(len(lo)))
    return f'''    %pz = arith.constant 0 : i8
    {o} = tensor.pad {i} low{lo} high{hi} {{
    ^bb0({ix}):
      tensor.yield %pz : i8
    }} : tensor<{f(m.batch, m.h, m.w, m.c)}xi8> to tensor<{f(m.batch, m.h + m.top + m.bottom, m.w + m.left + m.right, m.c)}xi8>
'''
def output_size(m, kh, kw, sh, sw, d=1):
    return (m.h + m.top + m.bottom - (kh - 1) * d - 1) // sh + 1, (m.w + m.left + m.right - kw) // sw + 1
def loops(parallel, reduction):
    return ', '.join(['"parallel"'] * parallel + ['"reduction"'] * reduction)
def header(v, oh, ow):
    m = v.image; b = f'{m.batch}x' if m.batch else ''; out = f'{b}{oh}x{ow}x{v.filters}'; padded = any((m.top, m.left, m.bottom, m.right))
    s = f'  func.func @{v.name}(%a: tensor<{b}{m.h}x{m.w}x{m.c}xi8>, %w: tensor<{v.kh}x{v.kw}x{m.c}x{v.filters}xi8>) -> tensor<{out}xi32> {{\n    %z = arith.constant 0 : i32\n'
    return s + (pad('%a', '%p', m) if padded else ''), '%p' if padded else '%a', f'{b}{m.h + m.top + m.bottom}x{m.w + m.left + m.right}x{m.c}', out
def raw_im2col(v):
    oh, ow = output_size(v.image, v.kh, v.kw, v.stride_h, v.stride_w, v.dilation_h); B, C = v.image.batch, v.image.c
    s, img, padded, out = header(v, oh, ow); M, K = B * oh * ow, v.kh * v.kw * C; win = f'{B}x{oh}x{ow}x{v.kh}x{v.kw}x{C}'
    return s + f'''    %e = tensor.empty() : tensor<{win}xi8>
    %g = linalg.generic {{indexing_maps = [affine_map<(n,h,w,y,x,c)->(n,h*{v.stride_h}+y*{v.dilation_h},w*{v.stride_w}+x,c)>, affine_map<(n,h,w,y,x,c)->(n,h,w,y,x,c)>], iterator_types = [{loops(6, 0)}]}} ins({img} : tensor<{padded}xi8>) outs(%e : tensor<{win}xi8>) {{
    ^bb0(%i: i8, %o: i8):
      linalg.yield %i : i8
    }} -> tensor<{win}xi8>
    %l = tensor.collapse_shape %g [[0, 1, 2], [3, 4, 5]] : tensor<{win}xi8> into tensor<{M}x{K}xi8>
    %k = tensor.collapse_shape %w [[0, 1, 2], [3]] : tensor<{v.kh}x{v.kw}x{C}x{v.filters}xi8> into tensor<{K}x{v.filters}xi8>
    %e2 = tensor.empty() : tensor<{M}x{v.filters}xi32>
    %f = linalg.fill ins(%z : i32) outs(%e2 : tensor<{M}x{v.filters}xi32>) -> tensor<{M}x{v.filters}xi32>
    %m = linalg.matmul ins(%l, %k : tensor<{M}x{K}xi8>, tensor<{K}x{v.filters}xi8>) outs(%f : tensor<{M}x{v.filters}xi32>) -> tensor<{M}x{v.filters}xi32>
    %r = tensor.expand_shape %m [[0, 1, 2], [3]] output_shape [{B}, {oh}, {ow}, {v.filters}] : tensor<{M}x{v.filters}xi32> into tensor<{out}xi32>
    return %r : tensor<{out}xi32>
  }}
'''
def raw_generic(v):
    s, img, padded, out = header(v, *output_size(v.image, v.kh, v.kw, v.stride_h, v.stride_w, v.dilation_h)); C = v.image.c
    return s + f'''    %e = tensor.empty() : tensor<{out}xi32>
    %f = linalg.fill ins(%z : i32) outs(%e : tensor<{out}xi32>) -> tensor<{out}xi32>
    %r = linalg.generic {{indexing_maps = [affine_map<(h,w,f,y,x,c)->(h*{v.stride_h}+y*{v.dilation_h},w*{v.stride_w}+x,c)>, affine_map<(h,w,f,y,x,c)->(y,x,c,f)>, affine_map<(h,w,f,y,x,c)->(h,w,f)>], iterator_types = [{loops(3, 3)}]}} ins({img}, %w : tensor<{padded}xi8>, tensor<{v.kh}x{v.kw}x{C}x{v.filters}xi8>) outs(%f : tensor<{out}xi32>) {{
    ^bb0(%i: i8, %j: i8, %o: i32):
      %0 = arith.extsi %i : i8 to i32
      %1 = arith.extsi %j : i8 to i32
      %2 = arith.muli %0, %1 : i32
      %3 = arith.addi %o, %2 : i32
      linalg.yield %3 : i32
    }} -> tensor<{out}xi32>
    return %r : tensor<{out}xi32>
  }}
'''
def native(v, bias):
    m, n, K, F, st, scale = v.image, v.name, v.k, v.filters, v.stride, v.scale; H, WI, C = m.h, m.w, m.c; padded = any((m.top, m.left, m.bottom, m.right))
    oh, ow = output_size(m, K, K, st, st); T = f'1x{oh}x{ow}x{F}'; P = f'1x{H + m.top + m.bottom}x{WI + m.left + m.right}x{C}'
    return f'''  func.func @{n}(%a: tensor<1x{H}x{WI}x{C}xi8>, %w: tensor<{K}x{K}x{C}x{F}xi8>) -> tensor<{T}xi8> {{
    %z = arith.constant 0 : i32
    %si = arith.constant {scale} : f32
    %so = arith.constant 4.0 : f32
    %zp = arith.constant 0.0 : f32
    %lo = arith.constant -128.0 : f32
    %hi = arith.constant 127.0 : f32
    %bias = arith.constant dense<{[int(v) for v in bias]}> : tensor<{F}xi32>
''' + (pad('%a', '%p', m) if padded else '') + f'''    %e = tensor.empty() : tensor<{T}xi32>
    %f = linalg.fill ins(%z : i32) outs(%e : tensor<{T}xi32>) -> tensor<{T}xi32>
    %r = linalg.conv_2d_nhwc_hwcf {{strides = dense<{st}> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}} ins({'%p' if padded else '%a'}, %w : tensor<{P}xi8>, tensor<{K}x{K}x{C}x{F}xi8>) outs(%f : tensor<{T}xi32>) -> tensor<{T}xi32>
    %qe = tensor.empty() : tensor<{T}xi8>
    %q = linalg.generic {{indexing_maps = [affine_map<(n,h,w,c)->(n,h,w,c)>, affine_map<(n,h,w,c)->(c)>, affine_map<(n,h,w,c)->(n,h,w,c)>], iterator_types = ["parallel","parallel","parallel","parallel"]}} ins(%r, %bias : tensor<{T}xi32>, tensor<{F}xi32>) outs(%qe : tensor<{T}xi8>) {{
    ^bb0(%in: i32, %b: i32, %o: i8):
      %0 = arith.addi %in, %b : i32
      %1 = arith.sitofp %0 : i32 to f32
      %2 = arith.mulf %1, %si : f32
      %3 = arith.divf %2, %so : f32
      %4 = math.roundeven %3 : f32
      %5 = arith.addf %4, %zp : f32
      %6 = arith.maximumf %5, %lo : f32
      %7 = arith.minimumf %6, %hi : f32
      %8 = arith.fptosi %7 : f32 to i8
      linalg.yield %8 : i8
    }} -> tensor<{T}xi8>
    return %q : tensor<{T}xi8>
  }}
'''
Image = collections.namedtuple('Image', 'batch h w c top left bottom right')
RawConv = collections.namedtuple('RawConv', 'name im2col image kh kw filters stride_h stride_w dilation_h')
NativeConv = collections.namedtuple('NativeConv', 'name image k filters stride scale')
Pad = collections.namedtuple('Pad', 'name image')
CASES = [
    RawConv('w_plain', False, Image(0, 20, 20, 16, 0, 0, 0, 0), 3, 3, 32, 1, 1, 1),
    RawConv('w_stride2', False, Image(0, 33, 35, 32, 1, 1, 1, 1), 3, 3, 48, 2, 2, 1),
    RawConv('w_mixed', False, Image(0, 24, 40, 24, 0, 0, 0, 0), 3, 5, 20, 1, 2, 1),
    RawConv('w_dilated', False, Image(0, 30, 18, 16, 0, 0, 0, 0), 3, 3, 64, 1, 1, 2),
    RawConv('w_oddc', False, Image(0, 19, 23, 5, 0, 0, 0, 0), 3, 3, 7, 1, 1, 1),
    RawConv('w_wide', False, Image(0, 5, 700, 8, 0, 0, 0, 0), 3, 3, 40, 1, 1, 1),
    RawConv('w_deep', False, Image(0, 8, 9, 700, 0, 0, 0, 0), 3, 3, 90, 1, 1, 1),
    RawConv('w_row', False, Image(0, 1, 64, 16, 0, 0, 0, 0), 1, 7, 33, 1, 1, 1),
    RawConv('w_batch', True, Image(3, 18, 21, 32, 1, 1, 1, 1), 3, 3, 50, 1, 1, 1),
    RawConv('w_batch2', True, Image(2, 29, 31, 48, 0, 1, 1, 0), 3, 2, 130, 2, 3, 1),
    RawConv('w_batchodd', True, Image(5, 11, 12, 13, 0, 0, 0, 0), 5, 5, 17, 1, 1, 1),
    Pad('p_even', Image(0, 40, 40, 64, 1, 1, 1, 1)),
    Pad('p_uneven', Image(0, 33, 50, 8, 3, 0, 0, 5)),
    Pad('p_batch', Image(4, 17, 31, 24, 0, 2, 7, 1)),
    Pad('p_top', Image(0, 16, 70, 40, 20, 0, 0, 0)),
    Pad('p_thin', Image(2, 100, 3, 72, 1, 1, 1, 1)),
    Pad('p_small', Image(0, 5, 5, 8, 1, 1, 1, 1)),
    NativeConv('q_37', Image(1, 37, 37, 24, 1, 1, 1, 1), 3, 40, 1, 0.001953125),
    NativeConv('q_wide', Image(1, 30, 30, 130, 0, 0, 0, 0), 3, 200, 1, 0.0009765625),
    NativeConv('q_five', Image(1, 41, 41, 48, 2, 2, 2, 2), 5, 72, 2, 0.0009765625),
    NativeConv('q_rect', Image(1, 20, 50, 32, 1, 1, 1, 1), 3, 64, 1, 0.001953125),
    NativeConv('q_small', Image(1, 9, 9, 512, 1, 1, 1, 1), 3, 300, 1, 0.00048828125),
    NativeConv('q_big', Image(1, 90, 90, 8, 1, 1, 1, 1), 3, 16, 2, 0.00390625),
]
def convolve(x, w, sh, sw, d=1):
    kh, kw = w.shape[:2]; oh, ow = (x.shape[1] - (kh - 1) * d - 1) // sh + 1, (x.shape[2] - kw) // sw + 1
    return sum(x[:, y * d:y * d + (oh - 1) * sh + 1:sh, q:q + (ow - 1) * sw + 1:sw] @ w[y, q] for y in range(kh) for q in range(kw))
os.makedirs(W, exist_ok=True); mlir = 'module {\n'; dec = []; rows = []
for k, v in enumerate(CASES):
    m = v.image; seeds = (1 << 32) + 2 * k + 1001, (1 << 32) + 2 * k + 1002; shapes = [[*([m.batch] if m.batch else []), m.h, m.w, m.c]]
    x = np.pad(gen(seeds[0], max(m.batch, 1) * m.h * m.w * m.c).reshape(max(m.batch, 1), m.h, m.w, m.c), ((0, 0), (m.top, m.bottom), (m.left, m.right), (0, 0)))
    if isinstance(v, RawConv):
        shapes.append([v.kh, v.kw, m.c, v.filters]); w = gen(seeds[1], np.prod(shapes[1])).reshape(shapes[1])
        mlir += raw_im2col(v) if v.im2col else raw_generic(v); o = convolve(x, w, v.stride_h, v.stride_w, v.dilation_h)
    elif isinstance(v, NativeConv):
        shapes.append([v.k, v.k, m.c, v.filters]); w = gen(seeds[1], np.prod(shapes[1])).reshape(shapes[1]); bias = gen(99 + k, v.filters) * 300; f = np.float32
        mlir += native(v, bias); o = (convolve(x, w, v.stride, v.stride) + bias).astype(f)
        o = np.minimum(np.maximum(np.rint(o * f(v.scale) / f(4)), f(-128)), f(127)).astype(np.int64)
    else:
        o = x; t = 'x'.join(map(str, shapes[0])); u = 'x'.join(map(str, ([m.batch] if m.batch else []) + list(x.shape[1:])))
        mlir += f'  func.func @{v.name}(%a: tensor<{t}xi8>) -> tensor<{u}xi8> {{\n' + pad('%a', '%r', m) + f'    return %r : tensor<{u}xi8>\n  }}\n'
    o = o.ravel(); checksum = int((o * ((np.arange(o.size) % 65521) + 1)).sum()) % 2**64; args = []
    for a, (shape, seed) in enumerate(zip(shapes, seeds)):
        dec.append(f'static const iree_hal_dim_t S{k}_{a}[] = {{{", ".join(map(str, shape))}}};'); args.append(f'{{{seed}ull, {len(shape)}, S{k}_{a}, IREE_HAL_ELEMENT_TYPE_SINT_8}}')
    rows.append(f'  {{"{v.name}", "module.{v.name}", {len(args)}, {{{", ".join(args)}}}, 1, 0, {{{checksum}ull}}, 1}},')
open(W + 'kernels.mlir', 'w').write(mlir + '}\n')
open(W + 'cases.h', 'w').write('\n'.join(dec + ['static const kcase_t CASES[] = {'] + rows + ['};', f'#define NCASES {len(CASES)}', '']))
