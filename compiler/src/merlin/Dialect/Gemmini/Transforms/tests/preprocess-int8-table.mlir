// RUN: iree-opt --iree-plugin=gemmini --split-input-file --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

#id = affine_map<(a,b)->(a,b)>

// relu(x * 0.05) / 0.03, written as three generics. Gemmini runs it as one scaled
// load and a ReLU store.
// CHECK-LABEL: func.func @rescaled_relu
//   CHECK-NOT:   arith.divf
//       CHECK:   linalg.generic {{.*}}iterator_types = ["parallel"]
//       CHECK:     arith.mulf
//       CHECK:     math.roundeven
//       CHECK:     arith.maximumf %{{.*}}, %cst{{.*}} : f32
//   CHECK-NOT:     math.roundeven
//       CHECK:     arith.fptosi
//   CHECK-NOT:   linalg.generic
func.func @rescaled_relu(%x: tensor<16x32xi8>) -> tensor<16x32xi8> {
  %in = arith.constant 0.05 : f32
  %out = arith.constant 0.03 : f32
  %zero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %ef = tensor.empty() : tensor<16x32xf32>
  %e = tensor.empty() : tensor<16x32xi8>
  %d = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x32xi8>) outs(%ef : tensor<16x32xf32>) {
  ^bb0(%a: i8, %o: f32):
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.mulf %1, %in : f32
    linalg.yield %2 : f32
  } -> tensor<16x32xf32>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%d : tensor<16x32xf32>) outs(%ef : tensor<16x32xf32>) {
  ^bb0(%a: f32, %o: f32):
    %1 = arith.cmpf ugt, %a, %zero : f32
    %2 = arith.select %1, %a, %zero : f32
    linalg.yield %2 : f32
  } -> tensor<16x32xf32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%r : tensor<16x32xf32>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: f32, %o: i8):
    %1 = arith.divf %a, %out : f32
    %2 = math.roundeven %1 : f32
    %3 = arith.maximumf %2, %low : f32
    %4 = arith.minimumf %3, %high : f32
    %5 = arith.fptosi %4 : f32 to i8
    linalg.yield %5 : i8
  } -> tensor<16x32xi8>
  return %q : tensor<16x32xi8>
}

// -----

#id = affine_map<(a,b)->(a,b)>

// Loading with scale 127/48 clips above 48, and storing with 48/127 scales back.
// CHECK-LABEL: func.func @relu_with_a_cap
//       CHECK:   linalg.generic
// CHECK-SAME:    iterator_types = ["parallel"]
//   CHECK-NOT:   tensor.extract
//       CHECK:   return
func.func @relu_with_a_cap(%x: tensor<16x32xi8>) -> tensor<16x32xi8> {
  %zero = arith.constant 0 : i8
  %cap = arith.constant 48 : i8
  %e = tensor.empty() : tensor<16x32xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x32xi8>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.maxsi %a, %zero : i8
    %2 = arith.minsi %1, %cap : i8
    linalg.yield %2 : i8
  } -> tensor<16x32xi8>
  return %r : tensor<16x32xi8>
}

// -----

#id = affine_map<(a,b)->(a,b)>

// The last entry is -1 >> 3, which is -1.
// CHECK-LABEL: func.func @leaky
//       CHECK:   arith.constant dense<"0x000102{{.*}}FF"> : tensor<256xi8>
//   CHECK-NOT:   arith.shrsi
//       CHECK:   tensor.extract
func.func @leaky(%x: tensor<16x32xi8>) -> tensor<16x32xi8> {
  %zero = arith.constant 0 : i8
  %three = arith.constant 3 : i8
  %e = tensor.empty() : tensor<16x32xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x32xi8>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.cmpi sgt, %a, %zero : i8
    %2 = arith.shrsi %a, %three : i8
    %3 = arith.select %1, %a, %2 : i8
    linalg.yield %3 : i8
  } -> tensor<16x32xi8>
  return %r : tensor<16x32xi8>
}

// -----

#id = affine_map<(a,b)->(a,b)>

// CHECK-LABEL: func.func @plain_relu
//   CHECK-NOT:   tensor.extract
//       CHECK:   arith.select
func.func @plain_relu(%x: tensor<16x32xi8>) -> tensor<16x32xi8> {
  %zero = arith.constant 0 : i8
  %e = tensor.empty() : tensor<16x32xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x32xi8>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.cmpi sgt, %a, %zero : i8
    %2 = arith.select %1, %a, %zero : i8
    linalg.yield %2 : i8
  } -> tensor<16x32xi8>
  return %r : tensor<16x32xi8>
}

// -----

#id = affine_map<(a,b)->(a,b)>
#swap = affine_map<(a,b)->(b,a)>

// A scale that is only known at run time, a second input and a transpose have no
// single table.
// CHECK-LABEL: func.func @no_table
//   CHECK-NOT:   tensor.extract
//       CHECK:   return
func.func @no_table(%x: tensor<16x16xi8>, %y: tensor<16x16xi8>, %s: f32) -> (tensor<16x16xi8>, tensor<16x16xi8>, tensor<16x16xi8>) {
  %six = arith.constant 6 : i8
  %zero = arith.constant 0 : i8
  %e = tensor.empty() : tensor<16x16xi8>
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x16xi8>) outs(%e : tensor<16x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.divf %1, %s : f32
    %3 = arith.fptosi %2 : f32 to i8
    linalg.yield %3 : i8
  } -> tensor<16x16xi8>
  %1 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %y : tensor<16x16xi8>, tensor<16x16xi8>) outs(%e : tensor<16x16xi8>) {
  ^bb0(%a: i8, %b: i8, %o: i8):
    %2 = arith.maxsi %a, %b : i8
    %3 = arith.minsi %2, %six : i8
    linalg.yield %3 : i8
  } -> tensor<16x16xi8>
  %2 = linalg.generic {indexing_maps = [#swap, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x16xi8>) outs(%e : tensor<16x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %3 = arith.maxsi %a, %zero : i8
    %4 = arith.minsi %3, %six : i8
    linalg.yield %4 : i8
  } -> tensor<16x16xi8>
  return %0, %1, %2 : tensor<16x16xi8>, tensor<16x16xi8>, tensor<16x16xi8>
}

// -----

#id = affine_map<(a,b)->(a,b)>

// The input comes out of a ReLU in another dispatch. A cap alone does not fit in
// one pass, because of negative inputs, but those never occur here.
// CHECK-LABEL: func.func @cap_after_relu
//       CHECK:   compute_barrier.start
//       CHECK:   linalg.generic
// CHECK-COUNT-2:   math.roundeven
//       CHECK:     arith.fptosi
func.func @cap_after_relu(%x: tensor<16x32xi8>) -> tensor<16x32xi8> {
  %zero = arith.constant 0 : i8
  %cap = arith.constant 48 : i8
  %e = tensor.empty() : tensor<16x32xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x32xi8>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.cmpi sgt, %a, %zero : i8
    %2 = arith.select %1, %a, %zero : i8
    linalg.yield %2 : i8
  } -> tensor<16x32xi8>
  %b = iree_tensor_ext.compute_barrier.start %r : tensor<16x32xi8> -> tensor<16x32xi8>
  %c = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%b : tensor<16x32xi8>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.minui %a, %cap : i8
    linalg.yield %1 : i8
  } -> tensor<16x32xi8>
  return %c : tensor<16x32xi8>
}

// -----

#id = affine_map<(a,b)->(a,b)>
#column = affine_map<(a,b)->(b)>
#row = affine_map<(a)->(a)>

// The dequantized operands sit in generics of their own, and one is broadcast.
// CHECK-LABEL: func.func @shortcut
//   CHECK-DAG:   arith.constant dense<{{.*}}> : tensor<256xi32>
//   CHECK-DAG:   arith.constant dense<{{.*}}> : tensor<256xi32>
//       CHECK:   linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<16x32xi8>, tensor<32xi8>)
//   CHECK-NOT:     arith.divf
//       CHECK:     arith.shrsi
//       CHECK:   return
func.func @shortcut(%x: tensor<16x32xi8>, %y: tensor<32xi8>) -> tensor<16x32xi8> {
  %sx = arith.constant 0.5 : f32
  %sy = arith.constant 0.25 : f32
  %so = arith.constant 0.75 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %ex = tensor.empty() : tensor<16x32xf32>
  %ey = tensor.empty() : tensor<32xf32>
  %e = tensor.empty() : tensor<16x32xi8>
  %fx = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<16x32xi8>) outs(%ex : tensor<16x32xf32>) {
  ^bb0(%a: i8, %o: f32):
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.mulf %1, %sx : f32
    linalg.yield %2 : f32
  } -> tensor<16x32xf32>
  %fy = linalg.generic {indexing_maps = [#row, #row], iterator_types = ["parallel"]} ins(%y : tensor<32xi8>) outs(%ey : tensor<32xf32>) {
  ^bb0(%a: i8, %o: f32):
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.mulf %1, %sy : f32
    linalg.yield %2 : f32
  } -> tensor<32xf32>
  %r = linalg.generic {indexing_maps = [#id, #column, #id], iterator_types = ["parallel", "parallel"]} ins(%fx, %fy : tensor<16x32xf32>, tensor<32xf32>) outs(%e : tensor<16x32xi8>) {
  ^bb0(%a: f32, %b: f32, %o: i8):
    %1 = arith.addf %a, %b : f32
    %2 = arith.divf %1, %so : f32
    %3 = math.roundeven %2 : f32
    %4 = arith.maximumf %3, %low : f32
    %5 = arith.minimumf %4, %high : f32
    %6 = arith.fptosi %5 : f32 to i8
    linalg.yield %6 : i8
  } -> tensor<16x32xi8>
  return %r : tensor<16x32xi8>
}
