// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export{loop-ws=true},canonicalize,cse))' | FileCheck %s

// The bounds constants pack the tile as K << 32 | J << 16 | I, in 16x16 blocks.

// Tiles are 8 blocks wide, so every tile row starts on a 64-byte line.
// CHECK-LABEL: func.func @aligned_rows
//   CHECK-DAG:   arith.constant 240518692865 : i64
//   CHECK-DAG:   arith.constant 68720001025 : i64
func.func @aligned_rows(%a: memref<16x2048xi8>, %b: memref<2048x2048xi8>, %c: memref<16x2048xi32>, %d: memref<0x0xi32>) {
  gemmini.tile_matmul %a, %b, %c, %d {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<16x2048xi8>, memref<2048x2048xi8>, memref<16x2048xi32>, memref<0x0xi32>
  return
}

// -----

// Rows are 1000 bytes apart, so no tile width lines them up.
// CHECK-LABEL: func.func @unaligned_rows
//   CHECK-DAG:   arith.constant 313532809217 : i64
func.func @unaligned_rows(%a: memref<16x2048xi8>, %b: memref<2048x1000xi8>, %c: memref<16x1000xi32>, %d: memref<0x0xi32>) {
  gemmini.tile_matmul %a, %b, %c, %d {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<16x2048xi8>, memref<2048x1000xi8>, memref<16x1000xi32>, memref<0x0xi32>
  return
}
