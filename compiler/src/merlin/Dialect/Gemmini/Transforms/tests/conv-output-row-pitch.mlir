// RUN: iree-opt %s --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export{loop-ws=true}))' | FileCheck %s

// config1 rs2 packs out_col_dim in bits 47:32. The hardware steps output rows by
// it, so it must be the 40-pixel pitch of the padded buffer, not the width 32:
// stride 1 << 48 | 40 << 32 | 32 << 16 | 32.
// CHECK-LABEL: func.func @padded_output
// CHECK: arith.constant 281646777499680 : i64
func.func @padded_output(%x: memref<1x34x34x16xi8>, %w: memref<3x3x16x16xi8>, %b: memref<16xi32>,
    %dst: memref<1x32x32x16xi8, strided<[20480, 640, 16, 1], offset: 656>>) {
  %n = arith.constant 32 : i64
  %k = arith.constant 3 : i64
  gemmini.tile_conv %x, %dst, %w, %b, %n, %n, %k {act = 0 : i64, inputDilation = 1 : i64,
      kernelDilation = 1 : i64, padding = 0 : i64, poolPadding = 0 : i64, poolSize = 0 : i64,
      poolStride = 0 : i64, scale = 1.0 : f32, stride = 1 : i64}
      : memref<1x34x34x16xi8>, memref<1x32x32x16xi8, strided<[20480, 640, 16, 1], offset: 656>>,
        memref<3x3x16x16xi8>, memref<16xi32>
  return
}
