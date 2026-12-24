// RUN: iree-opt --iree-plugin=gemmini --split-input-file --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

// Every function convolves and requantizes. They differ in the bias, the scale and
// how the ReLU is written.

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @max_after
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @max_after(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.maxsi %a, %zero : i8
    linalg.yield %1 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @select_less_than
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @select_less_than(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.cmpi slt, %a, %zero : i8
    %2 = arith.select %1, %zero, %a : i8
    linalg.yield %2 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @clip_from_zero
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @clip_from_zero(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant 0.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @max_before_requant
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @max_before_requant(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %m = arith.maxsi %b0, %zero32 : i32
    %1 = arith.sitofp %m : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @float_relu_between_quantizations
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @float_relu_between_quantizations(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %d = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%ef : tensor<8x8x16xf32>) {
  ^bb0(%a: i8, %o: f32):
    %1 = arith.sitofp %a : i8 to f32
    %2 = arith.mulf %1, %s : f32
    linalg.yield %2 : f32
  } -> tensor<8x8x16xf32>
  %p = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%d : tensor<8x8x16xf32>) outs(%ef : tensor<8x8x16xf32>) {
  ^bb0(%a: f32, %o: f32):
    %1 = arith.cmpf ugt, %a, %fzero : f32
    %2 = arith.select %1, %a, %fzero : f32
    linalg.yield %2 : f32
  } -> tensor<8x8x16xf32>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%p : tensor<8x8x16xf32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: f32, %o: i8):
    %1 = arith.divf %a, %s : f32
    %2 = math.roundeven %1 : f32
    %3 = arith.addf %2, %fzero : f32
    %4 = arith.maximumf %3, %low8 : f32
    %5 = arith.minimumf %4, %high8 : f32
    %6 = arith.fptosi %5 : f32 to i8
    linalg.yield %6 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @relu6
//   CHECK-NOT:   linalg.matmul
//       CHECK:   arith.select
//       CHECK:   %[[STORE:.+]] = iree_tensor_ext.compute_barrier.start
//       CHECK:   tensor.collapse_shape %[[STORE]]
//       CHECK:   %[[FLAT:.+]] = iree_tensor_ext.compute_barrier.start
//       CHECK:   linalg.generic {{.*}} ins(%[[FLAT]] : tensor<1024xi8>)
//       CHECK:     math.roundeven
//       CHECK:     math.roundeven
//       CHECK:   return
func.func @relu6(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.maxsi %a, %zero : i8
    %2 = arith.minsi %1, %six : i8
    linalg.yield %2 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @relu6_as_clip
//   CHECK-NOT:   linalg.matmul
//       CHECK:   arith.select
//       CHECK:   %[[STORE:.+]] = iree_tensor_ext.compute_barrier.start
//       CHECK:   tensor.collapse_shape %[[STORE]]
//       CHECK:   %[[FLAT:.+]] = iree_tensor_ext.compute_barrier.start
//       CHECK:   linalg.generic {{.*}} ins(%[[FLAT]] : tensor<1024xi8>)
//       CHECK:     math.roundeven
//       CHECK:     math.roundeven
//       CHECK:   return
func.func @relu6_as_clip(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant 0.0 : f32
  %high = arith.constant 48.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @min_is_not_relu
//   CHECK-NOT:   arith.select
//       CHECK:   iree_tensor_ext.compute_barrier.start
//   CHECK-NOT:   arith.select
//       CHECK:   arith.minsi
//       CHECK:   return
func.func @min_is_not_relu(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.minsi %a, %zero : i8
    linalg.yield %1 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @no_bias
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @no_bias(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %scale_out = arith.constant 400.0 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv : tensor<8x8x16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %o: i8):
    %1 = arith.sitofp %a : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.maxsi %a, %zero : i8
    linalg.yield %1 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}

// -----

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// CHECK-LABEL: func.func @no_division
//   CHECK-NOT:   linalg.matmul
//   CHECK-NOT:   compute_barrier
//       CHECK:   %[[SIGN:.+]] = arith.cmpi sgt, %[[X:.+]], %{{.*}} : i8
//       CHECK:   arith.select %[[SIGN]], %[[X]], %{{.*}} : i8
//   CHECK-NOT:   compute_barrier
//       CHECK:   return
func.func @no_division(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>, %init: tensor<8x8x16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 0.25 : f32
  %fzero = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %s = arith.constant 0.05 : f32
  %low8 = arith.constant -128.0 : f32
  %high8 = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i8
  %six = arith.constant 48 : i8
  %zero32 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<8x8x16xi8>
  %ef = tensor.empty() : tensor<8x8x16xf32>
  %conv = linalg.generic {indexing_maps = [#in, #ker, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<10x10x4xi8>, tensor<3x3x4x16xi8>) outs(%init : tensor<8x8x16xi32>) {
  ^bb0(%a: i8, %b: i8, %o: i32):
    %1 = arith.extsi %a : i8 to i32
    %2 = arith.extsi %b : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %o, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x16xi32>
  %q = linalg.generic {indexing_maps = [#id, #channel, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<8x8x16xi32>, tensor<16xi32>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %b0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %b0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %fzero : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q : tensor<8x8x16xi8>) outs(%e : tensor<8x8x16xi8>) {
  ^bb0(%a: i8, %o: i8):
    %1 = arith.maxsi %a, %zero : i8
    linalg.yield %1 : i8
  } -> tensor<8x8x16xi8>
  return %r : tensor<8x8x16xi8>
}
