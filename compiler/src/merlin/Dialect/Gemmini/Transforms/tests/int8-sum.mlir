// RUN: iree-opt --iree-plugin=gemmini --split-input-file --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export))' %s | FileCheck %s
// RUN: iree-opt --iree-plugin=gemmini --split-input-file --iree-gemmini-round-residual-operands --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export))' %s | FileCheck %s --check-prefix=ROUND

#id = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @add
//   CHECK-NOT:   linalg.generic
//       CHECK:   llvm.inline_asm{{.*}}"fence"
// CHECK-COUNT-3: gemmini.intr.config
//       CHECK:   gemmini.intr.mvin %
//   CHECK-NOT:   gemmini.intr.mvin2
//       CHECK:   llvm.inline_asm{{.*}}"fence"
//       CHECK:   gemmini.intr.mvin2 %
//       CHECK:   gemmini.intr.mvout %
//       CHECK:   llvm.inline_asm{{.*}}"fence"
func.func @add(%a: memref<256xi8>, %b: memref<256xi8>, %o: memref<256xi8>) {
  %lo = arith.constant -128 : i32
  %hi = arith.constant 127 : i32
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%a, %b : memref<256xi8>, memref<256xi8>) outs(%o : memref<256xi8>) {
  ^bb0(%x: i8, %y: i8, %z: i8):
    %0 = arith.extsi %x : i8 to i32
    %1 = arith.extsi %y : i8 to i32
    %2 = arith.addi %0, %1 : i32
    %3 = arith.maxsi %2, %lo : i32
    %4 = arith.minsi %3, %hi : i32
    %5 = arith.trunci %4 : i32 to i8
    linalg.yield %5 : i8
  }
  return
}

// -----

#id = affine_map<(d0) -> (d0)>

// Loading -b saturates for b = -128, so a third load adds the missing 1.
// CHECK-LABEL: func.func @sub
//       CHECK:   gemmini.intr.mvin %
//   CHECK-NOT:   gemmini.intr.mvin2
//       CHECK:   llvm.inline_asm{{.*}}"fence"
//       CHECK:   gemmini.intr.mvin2 %
//       CHECK:   gemmini.intr.mvin3 %
//       CHECK:   gemmini.intr.mvout %
func.func @sub(%a: memref<256xi8>, %b: memref<256xi8>, %o: memref<256xi32>) {
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%a, %b : memref<256xi8>, memref<256xi8>) outs(%o : memref<256xi32>) {
  ^bb0(%x: i8, %y: i8, %z: i32):
    %0 = arith.extsi %x : i8 to i32
    %1 = arith.extsi %y : i8 to i32
    %2 = arith.subi %0, %1 : i32
    linalg.yield %2 : i32
  }
  return
}

// -----

#id = affine_map<(d0) -> (d0)>

// An i8 add that wraps does not match a store that saturates.
// CHECK-LABEL: func.func @wrapping_add
//   CHECK-NOT:   gemmini.intr
//       CHECK:   linalg.generic
func.func @wrapping_add(%a: memref<256xi8>, %b: memref<256xi8>, %o: memref<256xi8>) {
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%a, %b : memref<256xi8>, memref<256xi8>) outs(%o : memref<256xi8>) {
  ^bb0(%x: i8, %y: i8, %z: i8):
    %0 = arith.extsi %x : i8 to i32
    %1 = arith.extsi %y : i8 to i32
    %2 = arith.addi %0, %1 : i32
    %3 = arith.trunci %2 : i32 to i8
    linalg.yield %3 : i8
  }
  return
}

// -----

#id = affine_map<(d0) -> (d0)>

// Gemmini rounds each rescaled operand, so this needs the option.
// CHECK-LABEL: func.func @rescaled_add
//   CHECK-NOT:   gemmini.intr
//       CHECK:   linalg.generic
// ROUND-LABEL: func.func @rescaled_add
//   ROUND-NOT:   linalg.generic
//       ROUND:   gemmini.intr.mvin2 %
func.func @rescaled_add(%a: memref<256xi8>, %b: memref<256xi8>, %o: memref<256xi8>) {
  %sa = arith.constant 0.3 : f32
  %sb = arith.constant 0.4 : f32
  %so = arith.constant 0.5 : f32
  %lo = arith.constant -128.0 : f32
  %hi = arith.constant 127.0 : f32
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%a, %b : memref<256xi8>, memref<256xi8>) outs(%o : memref<256xi8>) {
  ^bb0(%x: i8, %y: i8, %z: i8):
    %0 = arith.sitofp %x : i8 to f32
    %1 = arith.mulf %0, %sa : f32
    %2 = arith.sitofp %y : i8 to f32
    %3 = arith.mulf %2, %sb : f32
    %4 = arith.addf %1, %3 : f32
    %5 = arith.divf %4, %so : f32
    %6 = math.roundeven %5 : f32
    %7 = arith.maximumf %6, %lo : f32
    %8 = arith.minimumf %7, %hi : f32
    %9 = arith.fptosi %8 : f32 to i8
    linalg.yield %9 : i8
  }
  return
}

// -----

#id = affine_map<(d0) -> (d0)>

// One load and one store, each with its own scale.
// CHECK-LABEL: func.func @relu_with_a_cap
//   CHECK-NOT:   linalg.generic
// CHECK-COUNT-2: gemmini.intr.config
//   CHECK-NOT:   gemmini.intr.mvin2
//       CHECK:   gemmini.intr.mvin %
//       CHECK:   gemmini.intr.mvout %
func.func @relu_with_a_cap(%a: memref<256xi8>, %o: memref<256xi8>) {
  %zero = arith.constant 0 : i8
  %cap = arith.constant 48 : i8
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%a : memref<256xi8>) outs(%o : memref<256xi8>) {
  ^bb0(%x: i8, %z: i8):
    %0 = arith.maxsi %x, %zero : i8
    %1 = arith.minsi %0, %cap : i8
    linalg.yield %1 : i8
  }
  return
}
