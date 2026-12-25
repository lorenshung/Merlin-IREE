// RUN: iree-opt --iree-plugin=gemmini --split-input-file --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

#id = affine_map<(d0, d1) -> (d0, d1)>

// torch.add, torch.clamp and the casts arrive as an op each. They become one sum
// between barriers, which keep IREE from reshaping it.
// CHECK-LABEL: func.func @add
//       CHECK:   %[[A:.+]] = iree_tensor_ext.compute_barrier.start {{.*}} tensor<256xi8>
//       CHECK:   %[[B:.+]] = iree_tensor_ext.compute_barrier.start {{.*}} tensor<256xi8>
//       CHECK:   %[[SUM:.+]] = linalg.generic {{.*}} ins(%[[A]], %[[B]] : tensor<256xi8>, tensor<256xi8>)
//       CHECK:   arith.addi
//       CHECK:   iree_tensor_ext.compute_barrier.end %[[SUM]]
//   CHECK-NOT:   linalg.generic
func.func @add(%a: tensor<16x16xi8>, %b: tensor<16x16xi8>) -> tensor<16x16xi8> {
  %lo = arith.constant -128 : i32
  %hi = arith.constant 127 : i32
  %e = tensor.empty() : tensor<16x16xi32>
  %e8 = tensor.empty() : tensor<16x16xi8>
  %wide_a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<16x16xi8>) outs(%e : tensor<16x16xi32>) {
  ^bb0(%x: i8, %o: i32):
    %0 = arith.extsi %x : i8 to i32
    linalg.yield %0 : i32
  } -> tensor<16x16xi32>
  %wide_b = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%b : tensor<16x16xi8>) outs(%e : tensor<16x16xi32>) {
  ^bb0(%x: i8, %o: i32):
    %0 = arith.extsi %x : i8 to i32
    linalg.yield %0 : i32
  } -> tensor<16x16xi32>
  %sum = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%wide_a, %wide_b : tensor<16x16xi32>, tensor<16x16xi32>) outs(%e : tensor<16x16xi32>) {
  ^bb0(%x: i32, %y: i32, %o: i32):
    %0 = arith.addi %x, %y : i32
    linalg.yield %0 : i32
  } -> tensor<16x16xi32>
  %clipped = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%sum : tensor<16x16xi32>) outs(%e : tensor<16x16xi32>) {
  ^bb0(%x: i32, %o: i32):
    %0 = arith.cmpi slt, %x, %lo : i32
    %1 = arith.select %0, %lo, %x : i32
    %2 = arith.cmpi sgt, %1, %hi : i32
    %3 = arith.select %2, %hi, %1 : i32
    linalg.yield %3 : i32
  } -> tensor<16x16xi32>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%clipped : tensor<16x16xi32>) outs(%e8 : tensor<16x16xi8>) {
  ^bb0(%x: i32, %o: i8):
    %0 = arith.trunci %x : i32 to i8
    linalg.yield %0 : i8
  } -> tensor<16x16xi8>
  return %r : tensor<16x16xi8>
}

// -----

#a = affine_map<(b, m, n, k) -> (b, m, k)>
#b = affine_map<(b, m, n, k) -> (b, k, n)>
#o = affine_map<(b, m, n, k) -> (b, m, n)>

// CHECK-LABEL: func.func @bmm
//   CHECK-NOT:   linalg.generic
//       CHECK:   linalg.batch_matmul ins({{.*}} : tensor<2x16x32xi8>, tensor<2x32x16xi8>)
func.func @bmm(%x: tensor<2x16x32xi8>, %y: tensor<2x32x16xi8>, %init: tensor<2x16x16xi32>) -> tensor<2x16x16xi32> {
  %r = linalg.generic {indexing_maps = [#a, #b, #o], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%x, %y : tensor<2x16x32xi8>, tensor<2x32x16xi8>) outs(%init : tensor<2x16x16xi32>) {
  ^bb0(%i: i8, %j: i8, %s: i32):
    %0 = arith.extsi %i : i8 to i32
    %1 = arith.extsi %j : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %s, %2 : i32
    linalg.yield %3 : i32
  } -> tensor<2x16x16xi32>
  return %r : tensor<2x16x16xi32>
}
