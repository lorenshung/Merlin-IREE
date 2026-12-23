// RUN: iree-opt %s --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' | FileCheck %s

// A strided 1x1 convolution becomes a sampling copy and a matmul over pixels.
// CHECK-LABEL: func.func @strided_pointwise
// CHECK: linalg.generic
// CHECK-NOT: arith.muli
// CHECK: tensor.collapse_shape {{.*}} tensor<28x28x256xi8> into tensor<784x256xi8>
// CHECK: linalg.matmul ins({{.*}} : tensor<784x256xi8>, tensor<256x512xi8>)
// CHECK: tensor.expand_shape {{.*}} tensor<784x512xi32> into tensor<28x28x512xi32>
func.func @strided_pointwise(%x: tensor<56x56x256xi8>, %w: tensor<256x512xi8>, %init: tensor<28x28x512xi32>) -> tensor<28x28x512xi32> {
  %0 = linalg.generic {indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0 * 2, d1 * 2, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d3, d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%x, %w : tensor<56x56x256xi8>, tensor<256x512xi8>) outs(%init : tensor<28x28x512xi32>) {
  ^bb0(%i: i8, %f: i8, %o: i32):
    %1 = arith.extsi %i : i8 to i32
    %2 = arith.extsi %f : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<28x28x512xi32>
  return %0 : tensor<28x28x512xi32>
}
