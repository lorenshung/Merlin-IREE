// RUN: iree-opt --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

#in = affine_map<(h, w, f, y, x, c) -> (h * 2 + y, w * 2 + x, c)>
#uneven = affine_map<(h, w, f, y, x, c) -> (h * 2 + y, w + x, c)>
#ker = affine_map<(h, w, f, y, x, c) -> (y, x, c, f)>
#out = affine_map<(h, w, f, y, x, c) -> (h, w, f)>
#patch = affine_map<(h, w, f, y, x, c) -> (c, h * 4 + y, w * 4 + x)>
#id = affine_map<(h, w, f) -> (h, w, f)>
#channel = affine_map<(h, w, f) -> (f)>

// CHECK-LABEL: func.func @raw_conv
//       CHECK:   %[[WINDOWS:.+]] = linalg.generic
//       CHECK:   tensor.collapse_shape %[[WINDOWS]] {{.*}} : tensor<8x8x3x3x4xi8> into tensor<64x36xi8>
//       CHECK:   linalg.matmul ins({{.*}} : tensor<64x36xi8>, tensor<36x16xi8>) outs({{.*}} : tensor<64x16xi32>)
//       CHECK:   tensor.expand_shape {{.*}} : tensor<64x16xi32> into tensor<8x8x16xi32>
func.func @raw_conv(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi32> {
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  return %0 : tensor<8x8x16xi32>
}

// CHECK-LABEL: func.func @native_conv
//   CHECK-NOT:   linalg.matmul
//       CHECK:   return
func.func @native_conv(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @native_conv_relu
//   CHECK-NOT:   linalg.matmul
//       CHECK:   return
func.func @native_conv_relu(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %z = arith.constant 0 : i8
    %6 = arith.cmpi sgt, %a, %z : i8
    %7 = arith.select %6, %a, %z : i8
    linalg.yield %7 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// Gemmini has no zero point, and IREE fuses a shortcut addition into the store.
// CHECK-LABEL: func.func @zero_point
//       CHECK:   linalg.matmul ins({{.*}} : tensor<64x36xi8>, tensor<36x16xi8>)
func.func @zero_point(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 3.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @shortcut_add
//   CHECK-NOT:   linalg.matmul
//       CHECK:   %[[STORE:.+]] = iree_tensor_ext.compute_barrier.start
//       CHECK:   linalg.generic {{.*}}%[[STORE]]
//       CHECK:   return
func.func @shortcut_add(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>, %y: tensor<8x8x16xf32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  %d = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%ef : tensor<8x8x16xf32>) {
  ^bb0(%a: i8, %o: f32):
    %6 = arith.sitofp %a : i8 to f32
    %7 = arith.mulf %6, %scale_in : f32
    linalg.yield %7 : f32
  } -> tensor<8x8x16xf32>
  %s = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%d, %y : tensor<8x8x16xf32>, tensor<8x8x16xf32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: f32, %b: f32, %o: i8):
    %6 = arith.addf %a, %b : f32
    %7 = arith.fptosi %6 : f32 to i8
    linalg.yield %7 : i8
  } -> tensor<8x8x16xi8>
  return %s : tensor<8x8x16xi8>
}

// Gemmini adds one bias per channel and has one kernel size and one stride for both
// directions. A sliced input has gaps between its rows.
// CHECK-LABEL: func.func @per_pixel_bias
//       CHECK:   linalg.matmul ins({{.*}} : tensor<64x36xi8>, tensor<36x16xi8>)
func.func @per_pixel_bias(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<8x8x16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<8x8x16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @kernel_3x5
//       CHECK:   linalg.matmul ins({{.*}} : tensor<64x60xi8>, tensor<60x16xi8>)
func.func @kernel_3x5(%x: tensor<17x19x4xi8>, %w: tensor<3x5x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x19x4xi8>, tensor<3x5x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @uneven_stride
//       CHECK:   linalg.matmul ins({{.*}} : tensor<64x36xi8>, tensor<36x16xi8>)
func.func @uneven_stride(%x: tensor<17x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#uneven, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @sliced_input
//       CHECK:   linalg.matmul ins({{.*}} : tensor<64x36xi8>, tensor<36x16xi8>)
func.func @sliced_input(%image: tensor<20x20x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %x = tensor.extract_slice %image[1, 1, 0] [17, 17, 4] [1, 1, 1] : tensor<20x20x4xi8> to tensor<17x17x4xi8>
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %0 = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<17x17x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %6 = arith.sitofp %a : i32 to f32
    %7 = arith.mulf %6, %scale_in : f32
    %8 = arith.divf %7, %scale_out : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zero_point : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @batch_matmul
//       CHECK:   linalg.matmul ins({{.*}} : tensor<16x32xi8>, tensor<32x16xi8>)
//       CHECK:   linalg.matmul ins({{.*}} : tensor<16x32xi8>, tensor<32x16xi8>)
//   CHECK-NOT:   linalg.batch_matmul
func.func @batch_matmul(%a: tensor<2x16x32xi8>, %b: tensor<2x32x16xi8>, %init: tensor<2x16x16xi32>) -> tensor<2x16x16xi32> {
  %0 = linalg.batch_matmul ins(%a, %b : tensor<2x16x32xi8>, tensor<2x32x16xi8>) outs(%init : tensor<2x16x16xi32>) -> tensor<2x16x16xi32>
  return %0 : tensor<2x16x16xi32>
}

// CHECK-LABEL: func.func @float_patch_embedding
//       CHECK:   %[[WINDOWS:.+]] = linalg.generic
//       CHECK:     arith.extf {{.*}} : bf16 to f32
//       CHECK:   tensor.collapse_shape %[[WINDOWS]] {{.*}} : tensor<2x2x4x4x3xf32> into tensor<4x48xf32>
//       CHECK:   linalg.matmul ins({{.*}} : tensor<4x48xf32>, tensor<48x8xf32>) outs({{.*}} : tensor<4x8xf32>)
func.func @float_patch_embedding(%x: tensor<3x8x8xbf16>, %w: tensor<4x4x3x8xf32>, %init: tensor<2x2x8xf32>) -> tensor<2x2x8xf32> {
  %0 = linalg.generic {indexing_maps = [#patch, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<3x8x8xbf16>, tensor<4x4x3x8xf32>) outs(%init : tensor<2x2x8xf32>) {
  ^bb0(%a: bf16, %b: f32, %o: f32):
    %1 = arith.extf %a : bf16 to f32
    %2 = arith.mulf %1, %b : f32
    %3 = arith.addf %o, %2 : f32
    linalg.yield %3 : f32
  } -> tensor<2x2x8xf32>
  return %0 : tensor<2x2x8xf32>
}
