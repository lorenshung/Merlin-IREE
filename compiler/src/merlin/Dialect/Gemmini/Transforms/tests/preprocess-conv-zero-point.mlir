// RUN: iree-opt --iree-plugin=gemmini --split-input-file --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

#in = affine_map<(h,w,f,y,x,c)->(h+y,w+x,c)>
#ker = affine_map<(h,w,f,y,x,c)->(y,x,c,f)>
#out = affine_map<(h,w,f,y,x,c)->(h,w,f)>
#id = affine_map<(a,b,c)->(a,b,c)>
#channel = affine_map<(a,b,c)->(c)>

// Gemmini stores at most 127, so round(acc * 0.0033) - 128 needs one store for the
// low half of its range and one with a shifted bias for the high half.
// CHECK-LABEL: func.func @two_stores
//   CHECK-NOT:   linalg.matmul
//       CHECK:   iree_tensor_ext.compute_barrier.start
//       CHECK:   iree_tensor_ext.compute_barrier.start
//   CHECK-NOT:   compute_barrier
//       CHECK:   tensor.extract
//       CHECK:   tensor.extract
//       CHECK:   arith.addi %{{.*}} : i8
//       CHECK:   return
func.func @two_stores(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>) -> tensor<8x8x16xi8> {
  %scale = arith.constant 0.0033 : f32
  %zero_point = arith.constant -128.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i32
  %e32 = tensor.empty() : tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi8>
  %init = linalg.fill ins(%zero : i32) outs(%e32 : tensor<8x8x16xi32>) -> tensor<8x8x16xi32>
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
    %0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %scale : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zero_point : f32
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

// A shift of 128 * 256 rounds the same way everywhere, so one store is enough.
// CHECK-LABEL: func.func @one_store
//   CHECK-NOT:   linalg.matmul
//       CHECK:   arith.constant -32768 : i32
//       CHECK:   tensor.extract
//   CHECK-NOT:   tensor.extract
//       CHECK:   return
func.func @one_store(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>) -> tensor<8x8x16xi8> {
  %scale = arith.constant 0.00390625 : f32
  %zero_point = arith.constant -128.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i32
  %e32 = tensor.empty() : tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi8>
  %init = linalg.fill ins(%zero : i32) outs(%e32 : tensor<8x8x16xi32>) -> tensor<8x8x16xi32>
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
    %0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %scale : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zero_point : f32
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

// Clip bounds inside [-128, 127] and no zero point need one store, then a table.
// CHECK-LABEL: func.func @clip
//   CHECK-NOT:   linalg.matmul
//       CHECK:   iree_tensor_ext.compute_barrier.start
//   CHECK-NOT:   compute_barrier
//       CHECK:   tensor.extract
//       CHECK:   return
func.func @clip(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>) -> tensor<8x8x16xi8> {
  %scale = arith.constant 0.00390625 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -20.0 : f32
  %high = arith.constant 100.0 : f32
  %zero = arith.constant 0 : i32
  %e32 = tensor.empty() : tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi8>
  %init = linalg.fill ins(%zero : i32) outs(%e32 : tensor<8x8x16xi32>) -> tensor<8x8x16xi32>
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
    %2 = arith.mulf %1, %scale : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zero_point : f32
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

// The model rounds three times and Gemmini once. No scale near 1.744e-4 gives the
// model's result for every accumulator value, so one store is not enough even
// without a zero point.
// CHECK-LABEL: func.func @no_exact_scale
//   CHECK-NOT:   linalg.matmul
//       CHECK:   iree_tensor_ext.compute_barrier.start
//       CHECK:   iree_tensor_ext.compute_barrier.start
//       CHECK:   tensor.extract
//       CHECK:   return
func.func @no_exact_scale(%x: tensor<10x10x4xi8>, %w: tensor<3x3x4x16xi8>, %bias: tensor<16xi32>) -> tensor<8x8x16xi8> {
  %scale_in = arith.constant 2.0486515e-05 : f32
  %scale_out = arith.constant 0.117440075 : f32
  %zero_point = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i32
  %e32 = tensor.empty() : tensor<8x8x16xi32>
  %e = tensor.empty() : tensor<8x8x16xi8>
  %init = linalg.fill ins(%zero : i32) outs(%e32 : tensor<8x8x16xi32>) -> tensor<8x8x16xi32>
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
    %0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %scale_in : f32
    %3 = arith.divf %2, %scale_out : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zero_point : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<8x8x16xi8>
  return %q : tensor<8x8x16xi8>
}


// -----

#id = affine_map<(a,b)->(a,b)>
#column = affine_map<(a,b)->(b)>

// CHECK-LABEL: func.func @matmul
//       CHECK:   linalg.matmul
//       CHECK:   iree_tensor_ext.compute_barrier.start
//       CHECK:   linalg.matmul
//       CHECK:   iree_tensor_ext.compute_barrier.start
//   CHECK-NOT:   linalg.matmul
//       CHECK:   tensor.extract
//       CHECK:   tensor.extract
//       CHECK:   return
func.func @matmul(%x: tensor<32x64xi8>, %w: tensor<64x48xi8>, %bias: tensor<48xi32>) -> tensor<32x48xi8> {
  %scale = arith.constant 0.0033 : f32
  %zero_point = arith.constant -128.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %zero = arith.constant 0 : i32
  %e32 = tensor.empty() : tensor<32x48xi32>
  %e = tensor.empty() : tensor<32x48xi8>
  %init = linalg.fill ins(%zero : i32) outs(%e32 : tensor<32x48xi32>) -> tensor<32x48xi32>
  %mm = linalg.matmul ins(%x, %w : tensor<32x64xi8>, tensor<64x48xi8>) outs(%init : tensor<32x48xi32>) -> tensor<32x48xi32>
  %q = linalg.generic {indexing_maps = [#id, #column, #id], iterator_types = ["parallel", "parallel"]}
      ins(%mm, %bias : tensor<32x48xi32>, tensor<48xi32>) outs(%e : tensor<32x48xi8>) {
  ^bb0(%a: i32, %b: i32, %o: i8):
    %0 = arith.addi %a, %b : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %scale : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zero_point : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  } -> tensor<32x48xi8>
  return %q : tensor<32x48xi8>
}
