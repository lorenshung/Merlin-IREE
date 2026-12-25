// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-select-workgroup-tile))' | FileCheck %s --check-prefix=LOOP
// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export{loop-ws=true}))' | FileCheck %s

// LOOP-LABEL: func.func @one_loop_over_batches
//       LOOP:   scf.for
//       LOOP:     %[[ACC:.+]] = linalg.matmul ins({{.*}} : tensor<16x64xi8>, tensor<64x16xi8>)
//       LOOP:     linalg.generic {{.*}} iterator_types = ["parallel", "parallel"]} ins(%[[ACC]] : tensor<16x16xi32>)
//       LOOP:     tensor.insert_slice {{.*}} : tensor<16x16xi8> into tensor<32x16x16xi8>
func.func @one_loop_over_batches(%a: tensor<32x16x64xi8>, %b: tensor<32x64x16xi8>, %acc: tensor<32x16x16xi32>, %out: tensor<32x16x16xi8>) -> tensor<32x16x16xi8> {
  %0 = linalg.batch_matmul {lowering_config = #iree_cpu.lowering_config<distribution = [0, 0, 0]>} ins(%a, %b : tensor<32x16x64xi8>, tensor<32x64x16xi8>) outs(%acc : tensor<32x16x16xi32>) -> tensor<32x16x16xi32>
  %1 = linalg.generic {indexing_maps = [affine_map<(b, m, n) -> (b, m, n)>, affine_map<(b, m, n) -> (b, m, n)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%0 : tensor<32x16x16xi32>) outs(%out : tensor<32x16x16xi8>) {
  ^bb0(%x: i32, %o: i8):
    %2 = arith.trunci %x : i32 to i8
    linalg.yield %2 : i8
  } -> tensor<32x16x16xi8>
  return %1 : tensor<32x16x16xi8>
}

// -----

// CHECK-LABEL: func.func @synchronize_around_loop
//       CHECK:   llvm.inline_asm {{.*}}"fence"
// CHECK-COUNT-5: gemmini.intr.config %
//       CHECK:   scf.for
//   CHECK-NOT:     fence
//   CHECK-NOT:     gemmini.intr.config %
//       CHECK:     gemmini.intr.loop_ws %
//   CHECK-NOT:     fence
//       CHECK:   }
//       CHECK:   gemmini.intr.flush
//       CHECK:   llvm.inline_asm {{.*}}"fence"
func.func @synchronize_around_loop(%lhs: memref<32x16x64xi8>, %rhs: memref<32x64x16xi8>, %out: memref<32x16x16xi32>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %none = memref.alloca() : memref<0x0xi32>
  scf.for %i = %c0 to %c32 step %c1 {
    %a = memref.subview %lhs[%i, 0, 0] [1, 16, 64] [1, 1, 1] : memref<32x16x64xi8> to memref<16x64xi8, strided<[64, 1], offset: ?>>
    %b = memref.subview %rhs[%i, 0, 0] [1, 64, 16] [1, 1, 1] : memref<32x64x16xi8> to memref<64x16xi8, strided<[16, 1], offset: ?>>
    %c = memref.subview %out[%i, 0, 0] [1, 16, 16] [1, 1, 1] : memref<32x16x16xi32> to memref<16x16xi32, strided<[16, 1], offset: ?>>
    gemmini.tile_matmul %a, %b, %c, %none {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<16x64xi8, strided<[64, 1], offset: ?>>, memref<64x16xi8, strided<[16, 1], offset: ?>>, memref<16x16xi32, strided<[16, 1], offset: ?>>, memref<0x0xi32>
  }
  return
}

// -----

// The bias buffer must not take new stack on every iteration.
// CHECK-LABEL: func.func @keep_fences_around_stores
//       CHECK:   memref.alloca() : memref<1x16xi32>
//       CHECK:   scf.for
//   CHECK-NOT:     memref.alloca
//       CHECK:     memref.store
//       CHECK:     llvm.inline_asm {{.*}}"fence"
//       CHECK:     gemmini.intr.loop_ws %
//       CHECK:     llvm.inline_asm {{.*}}"fence"
//       CHECK:   }
func.func @keep_fences_around_stores(%lhs: memref<32x16x64xi8>, %rhs: memref<32x64x16xi8>, %out: memref<32x16x16xi32>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  scf.for %i = %c0 to %c32 step %c1 {
    %a = memref.subview %lhs[%i, 0, 0] [1, 16, 64] [1, 1, 1] : memref<32x16x64xi8> to memref<16x64xi8, strided<[64, 1], offset: ?>>
    %b = memref.subview %rhs[%i, 0, 0] [1, 64, 16] [1, 1, 1] : memref<32x64x16xi8> to memref<64x16xi8, strided<[16, 1], offset: ?>>
    %c = memref.subview %out[%i, 0, 0] [1, 16, 16] [1, 1, 1] : memref<32x16x16xi32> to memref<16x16xi32, strided<[16, 1], offset: ?>>
    %bias = memref.alloca() : memref<1x16xi32>
    memref.store %v, %bias[%c0, %c0] : memref<1x16xi32>
    gemmini.tile_matmul %a, %b, %c, %bias {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true, repeatingBias = true} : memref<16x64xi8, strided<[64, 1], offset: ?>>, memref<64x16xi8, strided<[16, 1], offset: ?>>, memref<16x16xi32, strided<[16, 1], offset: ?>>, memref<1x16xi32>
  }
  return
}

// -----

// Each matmul keeps B in one scratchpad half for all of its tiles. The fence
// stops the next matmul from loading its B there too early.
// CHECK-LABEL: func.func @fence_each_pinned_matmul
//       CHECK:   scf.for
//       CHECK:     llvm.inline_asm {{.*}}"fence"
// CHECK-COUNT-6:   gemmini.intr.loop_ws %
//       CHECK:     llvm.inline_asm {{.*}}"fence"
//       CHECK:   }
func.func @fence_each_pinned_matmul(%lhs: memref<2x128x256xi8>, %rhs: memref<2x256x128xi8>, %out: memref<2x128x128xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %none = memref.alloca() : memref<0x0xi32>
  scf.for %i = %c0 to %c2 step %c1 {
    %a = memref.subview %lhs[%i, 0, 0] [1, 128, 256] [1, 1, 1] : memref<2x128x256xi8> to memref<128x256xi8, strided<[256, 1], offset: ?>>
    %b = memref.subview %rhs[%i, 0, 0] [1, 256, 128] [1, 1, 1] : memref<2x256x128xi8> to memref<256x128xi8, strided<[128, 1], offset: ?>>
    %c = memref.subview %out[%i, 0, 0] [1, 128, 128] [1, 1, 1] : memref<2x128x128xi32> to memref<128x128xi32, strided<[128, 1], offset: ?>>
    gemmini.tile_matmul %a, %b, %c, %none {aScaleFactor = 1.0 : f32, bScaleFactor = 1.0 : f32, dScaleFactor = 1.0 : f32, act = 0 : i64, accScale = 1.0 : f32, bertScale = 0.0 : f32, dataflow = 1 : i64, fullC = true} : memref<128x256xi8, strided<[256, 1], offset: ?>>, memref<256x128xi8, strided<[128, 1], offset: ?>>, memref<128x128xi32, strided<[128, 1], offset: ?>>, memref<0x0xi32>
  }
  return
}
