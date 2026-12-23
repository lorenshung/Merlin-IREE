// RUN: iree-opt --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

// CHECK-LABEL: func.func @sum_rows
//       CHECK:   %[[ONES:.+]] = arith.constant dense<1> : tensor<1x32xi8>
//       CHECK:   linalg.matmul ins(%[[ONES]], {{.*}} : tensor<1x32xi8>, tensor<32x64xi8>) outs({{.*}} : tensor<1x64xi32>)
func.func @sum_rows(%x: tensor<32x64xi8>, %init: tensor<64xi32>) -> tensor<64xi32> {
  %0 = linalg.generic {indexing_maps = [affine_map<(r, c) -> (r, c)>, affine_map<(r, c) -> (c)>], iterator_types = ["reduction", "parallel"]}
      ins(%x : tensor<32x64xi8>) outs(%init : tensor<64xi32>) {
  ^bb0(%a: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.addi %1, %o : i32
    linalg.yield %2 : i32
  } -> tensor<64xi32>
  return %0 : tensor<64xi32>
}

// A window of 2 with stride 1 counts each inner element twice.
// CHECK-LABEL: func.func @pool
// CHECK-LITERAL: arith.constant dense<[[1, 0], [1, 1], [0, 1]]> : tensor<3x2xi8>
//       CHECK:   linalg.matmul ins({{.*}} : tensor<8x3xi8>, tensor<3x2xi8>) outs({{.*}} : tensor<8x2xi32>)
func.func @pool(%x: tensor<1x8x3xi8>, %w: tensor<2xi8>, %init: tensor<1x8x2xi32>) -> tensor<1x8x2xi32> {
  %0 = linalg.pooling_ncw_sum ins(%x, %w : tensor<1x8x3xi8>, tensor<2xi8>) outs(%init : tensor<1x8x2xi32>) -> tensor<1x8x2xi32>
  return %0 : tensor<1x8x2xi32>
}

// The kept dimension sits between two summed ones.
// CHECK-LABEL: func.func @kept_in_the_middle
//   CHECK-NOT:   linalg.matmul
//       CHECK:   return
func.func @kept_in_the_middle(%x: tensor<16x64x16xi8>, %init: tensor<64xi32>) -> tensor<64xi32> {
  %0 = linalg.generic {indexing_maps = [affine_map<(a, b, c) -> (a, b, c)>, affine_map<(a, b, c) -> (b)>], iterator_types = ["reduction", "parallel", "reduction"]}
      ins(%x : tensor<16x64x16xi8>) outs(%init : tensor<64xi32>) {
  ^bb0(%a: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.addi %1, %o : i32
    linalg.yield %2 : i32
  } -> tensor<64xi32>
  return %0 : tensor<64xi32>
}
