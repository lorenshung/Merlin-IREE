// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-lower-tile-to-isa))' | FileCheck %s

// CHECK-LABEL: func.func @raw_output
//   CHECK-NOT:   linalg.fill
//       CHECK:   gemmini.tile_matmul
func.func @raw_output(%a: memref<64x32xi8>, %b: memref<32x48xi8>, %o: memref<64x48xi32>) {
  %z = arith.constant 0 : i32
  linalg.fill ins(%z : i32) outs(%o : memref<64x48xi32>)
  linalg.matmul ins(%a, %b : memref<64x32xi8>, memref<32x48xi8>) outs(%o : memref<64x48xi32>)
  return
}

// -----

#id = affine_map<(d0, d1) -> (d0, d1)>

//       CHECK: memref.global "private" constant @int8_epilogue_table : memref<65536xi8> = dense<"0x00000101
// CHECK-LABEL: func.func @shortcut
//       CHECK:   %[[TABLE:.+]] = memref.get_global @int8_epilogue_table
//       CHECK:   linalg.generic
//   CHECK-NOT:     arith.divf
//       CHECK:     %[[ENTRY:.+]] = memref.load %[[TABLE]]
//       CHECK:     linalg.yield %[[ENTRY]]
func.func @shortcut(%a: memref<256x256xi8>, %b: memref<256x256xi8>, %o: memref<256x256xi8>) {
  %sa = arith.constant 5.000000e-01 : f32
  %sb = arith.constant 2.500000e-01 : f32
  %so = arith.constant 7.500000e-01 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%a, %b : memref<256x256xi8>, memref<256x256xi8>) outs(%o : memref<256x256xi8>) {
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

#id = affine_map<(d0, d1) -> (d0, d1)>

// The table of all pairs is bigger than this output, so each input gets its own.
//   CHECK-DAG: memref.global "private" constant @int8_epilogue_table{{.*}} : memref<256xi32>
//   CHECK-DAG: memref.global "private" constant @int8_epilogue_table{{.*}} : memref<256xi32>
// CHECK-LABEL: func.func @small_shortcut
//   CHECK-NOT:     arith.divf
//       CHECK:     arith.addi
//       CHECK:     arith.shrsi
//       CHECK:     %[[ENTRY:.+]] = arith.trunci
//       CHECK:     linalg.yield %[[ENTRY]]
func.func @small_shortcut(%a: memref<64x64xi8>, %b: memref<64x64xi8>, %o: memref<64x64xi8>) {
  %sa = arith.constant 5.000000e-01 : f32
  %sb = arith.constant 2.500000e-01 : f32
  %so = arith.constant 7.500000e-01 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%a, %b : memref<64x64xi8>, memref<64x64xi8>) outs(%o : memref<64x64xi8>) {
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

#id = affine_map<(d0, d1) -> (d0, d1)>

// Exact ties round to even, which a shift cannot do.
//   CHECK-NOT: memref.global
// CHECK-LABEL: func.func @small_shortcut_with_ties
//       CHECK:   arith.divf
func.func @small_shortcut_with_ties(%a: memref<64x64xi8>, %b: memref<64x64xi8>, %o: memref<64x64xi8>) {
  %sa = arith.constant 2.000000e+00 : f32
  %sb = arith.constant 1.000000e+00 : f32
  %so = arith.constant 4.000000e+00 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%a, %b : memref<64x64xi8>, memref<64x64xi8>) outs(%o : memref<64x64xi8>) {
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

#id = affine_map<(d0, d1) -> (d0, d1)>

//   CHECK-NOT: memref.global
// CHECK-LABEL: func.func @runtime_scale
//       CHECK:   arith.divf
func.func @runtime_scale(%a: memref<256x256xi8>, %o: memref<256x256xi8>, %s: f32) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%a : memref<256x256xi8>) outs(%o : memref<256x256xi8>) {
  ^bb0(%x: i8, %z: i8):
    %0 = arith.sitofp %x : i8 to f32
    %1 = arith.divf %0, %s : f32
    %2 = arith.fptosi %1 : f32 to i8
    linalg.yield %2 : i8
  }
  return
}
