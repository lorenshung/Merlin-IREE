// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' | FileCheck %s

// CHECK-LABEL: func.func @pad
//       CHECK:   iree_tensor_ext.bitcast %{{.+}} : tensor<4x56x56x64xi8> -> tensor<4x56x56x8xi64>
//       CHECK:   tensor.pad {{.*}} low[0, 1, 1, 0] high[0, 1, 1, 0]
//       CHECK:   iree_tensor_ext.bitcast %{{.+}} : tensor<4x58x58x8xi64> -> tensor<4x58x58x64xi8>
func.func @pad(%a: tensor<4x56x56x64xi8>) -> tensor<4x58x58x64xi8> {
  %z = arith.constant 0 : i8
  %0 = tensor.pad %a low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %z : i8
  } : tensor<4x56x56x64xi8> to tensor<4x58x58x64xi8>
  return %0 : tensor<4x58x58x64xi8>
}

// -----

// CHECK-LABEL: func.func @gather
//       CHECK:   linalg.generic {{.*}} ins(%{{.+}} : tensor<58x58x8xi64>) outs(%{{.+}} : tensor<56x56x3x3x8xi64>)
func.func @gather(%a: tensor<58x58x64xi8>) -> tensor<56x56x3x3x64xi8> {
  %e = tensor.empty() : tensor<56x56x3x3x64xi8>
  %0 = linalg.generic {indexing_maps = [affine_map<(h, w, y, x, c) -> (h + y, w + x, c)>, affine_map<(h, w, y, x, c) -> (h, w, y, x, c)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%a : tensor<58x58x64xi8>) outs(%e : tensor<56x56x3x3x64xi8>) {
  ^bb0(%x: i8, %o: i8):
    linalg.yield %x : i8
  } -> tensor<56x56x3x3x64xi8>
  return %0 : tensor<56x56x3x3x64xi8>
}

// -----

// Three-byte rows do not split into words.
// CHECK-LABEL: func.func @pad_rgb
//   CHECK-NOT:   iree_tensor_ext.bitcast
func.func @pad_rgb(%a: tensor<8x8x3xi8>) -> tensor<10x10x3xi8> {
  %z = arith.constant 0 : i8
  %0 = tensor.pad %a low[1, 1, 0] high[1, 1, 0] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %z : i8
  } : tensor<8x8x3xi8> to tensor<10x10x3xi8>
  return %0 : tensor<10x10x3xi8>
}

// -----

// A wide constant fp32 weight matrix is stored by output column, so the inner
// product reads it in order.
// CHECK-LABEL: func.func @output_layer
//       CHECK:   %[[W:.+]] = linalg.transpose {{.*}}permutation = [1, 0]
//       CHECK:   linalg.generic {{.*}}iterator_types = ["parallel", "parallel", "reduction"]
//   CHECK-NOT:   linalg.matmul
func.func @output_layer(%a: tensor<16x32xf32>) -> tensor<16x512xf32> {
  %w = arith.constant dense<1.000000e+00> : tensor<32x512xf32>
  %z = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<16x512xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<16x512xf32>) -> tensor<16x512xf32>
  %0 = linalg.matmul ins(%a, %w : tensor<16x32xf32>, tensor<32x512xf32>) outs(%f : tensor<16x512xf32>) -> tensor<16x512xf32>
  return %0 : tensor<16x512xf32>
}
