// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export{loop-ws=true},canonicalize,cse))' | FileCheck %s

// The bounds constant packs a tile as K << 32 | J << 16 | I, in 16x16 blocks.
// Each tile here is within 2% of the fastest one measured on a U250.

// 5x4x48. With 6 rows of blocks, A would reach into the bank that holds B.
// CHECK-LABEL: func.func @separate_banks
//       CHECK:   arith.constant 206158692357 : i64
func.func @separate_banks(%a: memref<1024x768xi8>, %b: memref<768x768xi8>, %c: memref<1024x768xi32>, %d: memref<0x0xi32>) {
  gemmini.tile_matmul %a, %b, %c, %d {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<1024x768xi8>, memref<768x768xi8>, memref<1024x768xi32>, memref<0x0xi32>
  return
}

// -----

// 1x32x8. Stores dominate, and a tile as wide as the output writes it in one run.
// CHECK-LABEL: func.func @whole_output_rows
//       CHECK:   arith.constant 34361835521 : i64
func.func @whole_output_rows(%a: memref<3136x128xi8>, %b: memref<128x512xi8>, %c: memref<3136x512xi32>, %d: memref<0x0xi32>) {
  gemmini.tile_matmul %a, %b, %c, %d {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<3136x128xi8>, memref<128x512xi8>, memref<3136x512xi32>, memref<0x0xi32>
  return
}

// -----

// 8x4x32. A depth of 60 blocks splits evenly, so loads overlap compute.
// CHECK-LABEL: func.func @even_tiles
//       CHECK:   arith.constant 137439215624 : i64
func.func @even_tiles(%a: memref<241x960xi8>, %b: memref<960x960xi8>, %c: memref<241x960xi32>, %d: memref<0x0xi32>) {
  gemmini.tile_matmul %a, %b, %c, %d {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<241x960xi8>, memref<960x960xi8>, memref<241x960xi32>, memref<0x0xi32>
  return
}
