// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-lower-tile-to-isa))' | FileCheck %s

#id = affine_map<(a,b)->(a,b)>
#column = affine_map<(a,b)->(b)>

// The accumulator starts at 37, so the bias becomes bias + 37. The scale is one
// multiply.
// CHECK-LABEL: func.func @start
//       CHECK:   %[[START:.+]] = arith.constant 37 : i32
//       CHECK:   linalg.generic
//       CHECK:     arith.addi %{{.*}}, %[[START]] : i32
//       CHECK:   gemmini.tile_matmul {{.*}}accScale = 6.250000e-02 : f32{{.*}}repeatingBias = true
//   CHECK-NOT:   linalg.generic
func.func @start(%x: memref<32x64xi8>, %w: memref<64x48xi8>, %bias: memref<48xi32>, %out: memref<32x48xi8>) {
  %start = arith.constant 37 : i32
  %si = arith.constant 0.0625 : f32
  %zp = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %acc = memref.alloca() : memref<32x48xi32>
  linalg.fill ins(%start : i32) outs(%acc : memref<32x48xi32>)
  linalg.matmul ins(%x, %w : memref<32x64xi8>, memref<64x48xi8>) outs(%acc : memref<32x48xi32>)
  %biased = memref.alloca() : memref<32x48xi32>
  linalg.generic {indexing_maps = [#id, #column, #id], iterator_types = ["parallel", "parallel"]}
      ins(%acc, %bias : memref<32x48xi32>, memref<48xi32>) outs(%biased : memref<32x48xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %0 = arith.addi %a, %b : i32
    linalg.yield %0 : i32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%biased : memref<32x48xi32>) outs(%out : memref<32x48xi8>) {
  ^bb0(%0: i32, %o: i8):
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  }
  return
}

// -----

#id = affine_map<(a,b)->(a,b)>
#column = affine_map<(a,b)->(b)>

// 1.5005807e-4 / 0.17816481 is 8.42242898e-4 in f32, but the scale one step away
// from it gives the model's result for every accumulator value.
// CHECK-LABEL: func.func @neighbouring_scale
//       CHECK:   gemmini.tile_matmul {{.*}}accScale = 8.42243083E-4 : f32
//   CHECK-NOT:   math.roundeven
func.func @neighbouring_scale(%x: memref<32x64xi8>, %w: memref<64x48xi8>, %bias: memref<48xi32>, %out: memref<32x48xi8>) {
  %start = arith.constant 0 : i32
  %si = arith.constant 1.5005807e-04 : f32
  %so = arith.constant 0.17816481 : f32
  %zp = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %acc = memref.alloca() : memref<32x48xi32>
  linalg.fill ins(%start : i32) outs(%acc : memref<32x48xi32>)
  linalg.matmul ins(%x, %w : memref<32x64xi8>, memref<64x48xi8>) outs(%acc : memref<32x48xi32>)
  %biased = memref.alloca() : memref<32x48xi32>
  linalg.generic {indexing_maps = [#id, #column, #id], iterator_types = ["parallel", "parallel"]}
      ins(%acc, %bias : memref<32x48xi32>, memref<48xi32>) outs(%biased : memref<32x48xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %0 = arith.addi %a, %b : i32
    linalg.yield %0 : i32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%biased : memref<32x48xi32>) outs(%out : memref<32x48xi8>) {
  ^bb0(%0: i32, %o: i8):
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %3 = arith.divf %2, %so : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  }
  return
}

// -----

#id = affine_map<(a,b)->(a,b)>
#column = affine_map<(a,b)->(b)>

// No scale is exact here, so Rocket rounds as the model does.
// CHECK-LABEL: func.func @no_exact_scale
//       CHECK:   gemmini.tile_matmul {{.*}}accScale = 1.000000e+00 : f32{{.*}}fullC = true
//       CHECK:   math.roundeven
func.func @no_exact_scale(%x: memref<32x64xi8>, %w: memref<64x48xi8>, %bias: memref<48xi32>, %out: memref<32x48xi8>) {
  %start = arith.constant 0 : i32
  %si = arith.constant 2.0486515e-05 : f32
  %so = arith.constant 0.117440075 : f32
  %zp = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %acc = memref.alloca() : memref<32x48xi32>
  linalg.fill ins(%start : i32) outs(%acc : memref<32x48xi32>)
  linalg.matmul ins(%x, %w : memref<32x64xi8>, memref<64x48xi8>) outs(%acc : memref<32x48xi32>)
  %biased = memref.alloca() : memref<32x48xi32>
  linalg.generic {indexing_maps = [#id, #column, #id], iterator_types = ["parallel", "parallel"]}
      ins(%acc, %bias : memref<32x48xi32>, memref<48xi32>) outs(%biased : memref<32x48xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %0 = arith.addi %a, %b : i32
    linalg.yield %0 : i32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%biased : memref<32x48xi32>) outs(%out : memref<32x48xi8>) {
  ^bb0(%0: i32, %o: i8):
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %3 = arith.divf %2, %so : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %low : f32
    %7 = arith.minimumf %6, %high : f32
    %8 = arith.fptosi %7 : f32 to i8
    linalg.yield %8 : i8
  }
  return
}

// -----

// Only an integer start can move into the bias.
// CHECK-LABEL: func.func @float_start
//       CHECK:   linalg.fill
//       CHECK:   gemmini.tile_matmul
func.func @float_start(%x: memref<16x16xf8E4M3FN>, %w: memref<16x16xf8E4M3FN>, %out: memref<16x16xbf16>) {
  %start = arith.constant 1.5 : bf16
  linalg.fill ins(%start : bf16) outs(%out : memref<16x16xbf16>)
  linalg.matmul ins(%x, %w : memref<16x16xf8E4M3FN>, memref<16x16xf8E4M3FN>) outs(%out : memref<16x16xbf16>)
  return
}
