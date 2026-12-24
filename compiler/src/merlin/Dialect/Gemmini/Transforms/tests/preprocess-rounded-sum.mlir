// RUN: iree-opt --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s --check-prefix=EXACT
// RUN: iree-opt --iree-plugin=gemmini --iree-gemmini-round-residual-operands --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s --check-prefix=ROUND

#id = affine_map<(d0, d1) -> (d0, d1)>
#x = affine_map<(d0, d1, d2) -> (d0, d2)>
#t = affine_map<(d0, d1) -> (d1, d0)>
#w = affine_map<(d0, d1, d2) -> (d2, d1)>
#o = affine_map<(d0, d1, d2) -> (d0, d1)>

// IREE fuses the shortcut into the matmul's dispatch, where Rocket adds. If each
// operand may round first, the addition gets its own dispatch and both operands
// arrive as i8.
// EXACT-LABEL: func.func @shortcut
//   EXACT-NOT:   compute_barrier.start
// ROUND-LABEL: func.func @shortcut
//       ROUND:   linalg.generic {{.*}}"reduction"
//       ROUND:   %[[MAIN:.+]] = linalg.generic
//       ROUND:   %[[ENDED:.+]] = iree_tensor_ext.compute_barrier.start %[[MAIN]] : tensor<64x64xi8>
//       ROUND:   tensor.collapse_shape %[[ENDED]]
//       ROUND:   %[[I8:.+]] = iree_tensor_ext.compute_barrier.start {{.*}} tensor<4096xi8>
//       ROUND:   linalg.generic {{.*}} ins(%[[I8]], %{{.+}} : tensor<4096xi8>, tensor<4096xi8>)
//       ROUND:   arith.addf
//       ROUND:   math.roundeven
//  ROUND-NEXT:   arith.maximumf
//  ROUND-NEXT:   arith.minimumf
//  ROUND-NEXT:   arith.fptosi
func.func @shortcut(%input: tensor<64x64xi8>, %weights: tensor<64x64xi8>, %other: tensor<64x64xi8>) -> tensor<64x64xi8> {
  %c0 = arith.constant 0 : i32
  %zero = arith.constant 0.0 : f32
  %rescale = arith.constant 0.002 : f32
  %s0 = arith.constant 0.05 : f32
  %s1 = arith.constant 0.04 : f32
  %s2 = arith.constant 0.06 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %e32 = tensor.empty() : tensor<64x64xi32>
  %e8 = tensor.empty() : tensor<64x64xi8>
  %init = linalg.fill ins(%c0 : i32) outs(%e32 : tensor<64x64xi32>) -> tensor<64x64xi32>
  %product = linalg.generic {indexing_maps = [#x, #w, #o], iterator_types = ["parallel", "parallel", "reduction"]} ins(%input, %weights : tensor<64x64xi8>, tensor<64x64xi8>) outs(%init : tensor<64x64xi32>) {
  ^bb0(%a: i8, %b: i8, %acc: i32):
    %0 = arith.extsi %a : i8 to i32
    %1 = arith.extsi %b : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %acc, %2 : i32
    linalg.yield %3 : i32
  } -> tensor<64x64xi32>
  %main = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%product : tensor<64x64xi32>) outs(%e8 : tensor<64x64xi8>) {
  ^bb0(%a: i32, %b: i8):
    %0 = arith.sitofp %a : i32 to f32
    %1 = arith.mulf %0, %rescale : f32
    %2 = arith.divf %1, %s0 : f32
    %3 = math.roundeven %2 : f32
    %4 = arith.addf %3, %zero : f32
    %5 = arith.maximumf %4, %lo : f32
    %6 = arith.minimumf %5, %hi : f32
    %7 = arith.fptosi %6 : f32 to i8
    linalg.yield %7 : i8
  } -> tensor<64x64xi8>
  %sum = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%main, %other : tensor<64x64xi8>, tensor<64x64xi8>) outs(%e8 : tensor<64x64xi8>) {
  ^bb0(%a: i8, %b: i8, %c: i8):
    %0 = arith.sitofp %a : i8 to f32
    %1 = arith.mulf %0, %s0 : f32
    %2 = arith.sitofp %b : i8 to f32
    %3 = arith.mulf %2, %s1 : f32
    %4 = arith.addf %1, %3 : f32
    %5 = arith.divf %4, %s2 : f32
    %6 = math.roundeven %5 : f32
    %7 = arith.addf %6, %zero : f32
    %8 = arith.maximumf %7, %lo : f32
    %9 = arith.minimumf %8, %hi : f32
    %10 = arith.fptosi %9 : f32 to i8
    linalg.yield %10 : i8
  } -> tensor<64x64xi8>
  return %sum : tensor<64x64xi8>
}

// IREE moves a transpose into the addition when a later op wants that layout.
// Gemmini adds in the layout of the operands. Quantizing the sum again must not
// change its scales, 0.05 / 0.06 and 0.04 / 0.06.
// EXACT-LABEL: func.func @transposed
//   EXACT-NOT:   compute_barrier.start
// ROUND-LABEL: func.func @transposed
//  ROUND-SAME:   %[[A:.+]]: tensor<32x64xi8>, %[[B:.+]]: tensor<32x64xi8>
//   ROUND-DAG:   %[[S0:.+]] = arith.constant 0.8333
//   ROUND-DAG:   %[[S1:.+]] = arith.constant 0.6666
//       ROUND:   tensor.collapse_shape %[[A]]
//       ROUND:   linalg.generic {{.*}} ins(%{{.+}}, %{{.+}} : tensor<2048xi8>, tensor<2048xi8>)
//       ROUND:   arith.mulf %{{.+}}, %[[S0]]
//       ROUND:   arith.mulf %{{.+}}, %[[S1]]
//       ROUND:   %[[SUM:.+]] = tensor.expand_shape
//       ROUND:   linalg.generic {{.*}} ins(%[[SUM]] : tensor<32x64xi8>) outs(%{{.+}} : tensor<64x32xi8>)
func.func @transposed(%x: tensor<32x64xi8>, %y: tensor<32x64xi8>) -> tensor<64x32xi8> {
  %s0 = arith.constant 0.05 : f32
  %s1 = arith.constant 0.04 : f32
  %s2 = arith.constant 0.06 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  %c0 = arith.constant 0 : i8
  %ef = tensor.empty() : tensor<64x32xf32>
  %e8 = tensor.empty() : tensor<64x32xi8>
  %total = linalg.generic {indexing_maps = [#t, #t, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %y : tensor<32x64xi8>, tensor<32x64xi8>) outs(%ef : tensor<64x32xf32>) {
  ^bb0(%a: i8, %b: i8, %c: f32):
    %0 = arith.sitofp %a : i8 to f32
    %1 = arith.mulf %0, %s0 : f32
    %2 = arith.sitofp %b : i8 to f32
    %3 = arith.mulf %2, %s1 : f32
    %4 = arith.addf %1, %3 : f32
    linalg.yield %4 : f32
  } -> tensor<64x32xf32>
  %sum = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%total : tensor<64x32xf32>) outs(%e8 : tensor<64x32xi8>) {
  ^bb0(%a: f32, %b: i8):
    %0 = arith.divf %a, %s2 : f32
    %1 = math.roundeven %0 : f32
    %2 = arith.maximumf %1, %lo : f32
    %3 = arith.minimumf %2, %hi : f32
    %4 = arith.fptosi %3 : f32 to i8
    %5 = arith.maxsi %4, %c0 : i8
    %6 = arith.sitofp %5 : i8 to f32
    %7 = math.roundeven %6 : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<64x32xi8>
  return %sum : tensor<64x32xi8>
}
