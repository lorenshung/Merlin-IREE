// RUN: iree-opt --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

#in = affine_map<(h, w, f, y, x, c) -> (h * 2 + y, w * 2 + x, c)>
#ker = affine_map<(h, w, f, y, x, c) -> (y, x, c, f)>
#out = affine_map<(h, w, f, y, x, c) -> (h, w, f)>
#patch = affine_map<(h, w, f, y, x, c) -> (c, h * 4 + y, w * 4 + x)>
#id = affine_map<(h, w, f) -> (h, w, f)>
#channel = affine_map<(h, w, f) -> (f)>

// Without a bias and an i8 output there is no hardware convolution to use.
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

// A biased convolution that ends in i8 stays whole for the hardware loop.
// CHECK-LABEL: func.func @native_conv
//   CHECK-NOT:   linalg.matmul
//       CHECK:   return
func.func @native_conv(%x: tensor<17x17x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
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
  %5 = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %6 = arith.addi %a, %b : i32
    linalg.yield %6 : i32
  } -> tensor<8x8x16xi32>
  %e8 = tensor.empty() : tensor<8x8x16xi8>
  %7 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%5 : tensor<8x8x16xi32>) outs(%e8 : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %8 = arith.trunci %a : i32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  return %7 : tensor<8x8x16xi8>
}

// CHECK-LABEL: func.func @batch_matmul
//       CHECK:   linalg.matmul ins({{.*}} : tensor<16x32xi8>, tensor<32x16xi8>)
//       CHECK:   linalg.matmul ins({{.*}} : tensor<16x32xi8>, tensor<32x16xi8>)
//   CHECK-NOT:   linalg.batch_matmul
func.func @batch_matmul(%a: tensor<2x16x32xi8>, %b: tensor<2x32x16xi8>, %init: tensor<2x16x16xi32>) -> tensor<2x16x16xi32> {
  %0 = linalg.batch_matmul ins(%a, %b : tensor<2x16x32xi8>, tensor<2x32x16xi8>) outs(%init : tensor<2x16x16xi32>) -> tensor<2x16x16xi32>
  return %0 : tensor<2x16x16xi32>
}

// Rocket runs fp32 convolutions, and a matmul reads their filters in order.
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
