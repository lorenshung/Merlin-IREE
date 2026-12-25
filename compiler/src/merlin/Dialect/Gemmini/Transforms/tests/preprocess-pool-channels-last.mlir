// RUN: iree-opt --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

#in = affine_map<(d0, d1, d2, d3, d4) -> (d1 * 2 + d3, d2 * 2 + d4, d0)>
#window = affine_map<(d0, d1, d2, d3, d4) -> (d3, d4)>
#out = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
#first = affine_map<(d0, d1, d2) -> (d2, d0, d1)>
#id = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// Gemmini's pooled store writes channels last, so the pool takes over the copy.
//   CHECK-DAG: #[[$IN:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0 * 2 + d3, d1 * 2 + d4, d2)>
//   CHECK-DAG: #[[$OUT:.+]] = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
// CHECK-LABEL: func.func @pool
//       CHECK:   %[[FILL:.+]] = linalg.fill {{.*}} -> tensor<27x27x32xi8>
//       CHECK:   %[[POOL:.+]] = linalg.generic {indexing_maps = [#[[$IN]], #{{.+}}, #[[$OUT]]]
//  CHECK-SAME:   outs(%[[FILL]]
//       CHECK:   return %[[POOL]]
func.func @pool(%image: tensor<56x56x32xi8>) -> tensor<27x27x32xi8> {
  %low = arith.constant -128 : i8
  %e = tensor.empty() : tensor<32x27x27xi8>
  %window = tensor.empty() : tensor<3x3xi8>
  %last = tensor.empty() : tensor<27x27x32xi8>
  %f = linalg.fill ins(%low : i8) outs(%e : tensor<32x27x27xi8>) -> tensor<32x27x27xi8>
  %p = linalg.generic {indexing_maps = [#in, #window, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%image, %window : tensor<56x56x32xi8>, tensor<3x3xi8>) outs(%f : tensor<32x27x27xi8>) {
  ^bb0(%x: i8, %w: i8, %acc: i8):
    %0 = arith.maxsi %acc, %x : i8
    linalg.yield %0 : i8
  } -> tensor<32x27x27xi8>
  %t = linalg.generic {indexing_maps = [#first, #id], iterator_types = ["parallel", "parallel", "parallel"]} ins(%p : tensor<32x27x27xi8>) outs(%last : tensor<27x27x32xi8>) {
  ^bb0(%x: i8, %y: i8):
    linalg.yield %x : i8
  } -> tensor<27x27x32xi8>
  return %t : tensor<27x27x32xi8>
}
