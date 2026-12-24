// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-lower-tile-to-isa))' | FileCheck %s

#in = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0 + d3, d1 + d4, d5)>
#filter = affine_map<(d0, d1, d2, d3, d4, d5) -> (d3, d4, d5, d2)>
#out = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2)>
#id = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#bias = affine_map<(d0, d1, d2) -> (d2)>

// CHECK-LABEL: func.func @stride1_relu_into_padded_slice
// CHECK-NOT: linalg.generic
// CHECK: gemmini.tile_conv {{.*}}act = 1 : i64{{.*}}strided<[{{.*}}, 640, 16, 1], offset: 656>
// CHECK-NOT: linalg.generic
func.func @stride1_relu_into_padded_slice(%x: memref<34x34x16xi8>, %w: memref<3x3x16x16xi8>,
    %b: memref<16xi32>, %dst: memref<40x40x16xi8>) {
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 0 : i32
  %si = arith.constant 6.250000e-02 : f32
  %so = arith.constant 4.000000e+00 : f32
  %zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  %acc = memref.alloca() : memref<32x32x16xi32>
  linalg.fill ins(%c0 : i32) outs(%acc : memref<32x32x16xi32>)
  linalg.generic {indexing_maps = [#in, #filter, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : memref<34x34x16xi8>, memref<3x3x16x16xi8>) outs(%acc : memref<32x32x16xi32>) {
  ^bb0(%i: i8, %f: i8, %o: i32):
    %0 = arith.extsi %i : i8 to i32
    %1 = arith.extsi %f : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %o, %2 : i32
    linalg.yield %3 : i32
  }
  %slice = memref.subview %dst[1, 1, 0] [32, 32, 16] [1, 1, 1]
      : memref<40x40x16xi8> to memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>
  linalg.generic {indexing_maps = [#id, #bias, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%acc, %b : memref<32x32x16xi32>, memref<16xi32>)
      outs(%slice : memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>) {
  ^bb0(%i: i32, %bi: i32, %o: i8):
    %0 = arith.addi %i, %bi : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %3 = arith.divf %2, %so : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    %9 = arith.cmpi sgt, %8, %c0_i8 : i8
    %10 = arith.select %9, %8, %c0_i8 : i8
    linalg.yield %10 : i8
  }
  return
}

// CHECK-LABEL: func.func @no_bias_and_no_division
// CHECK: %[[BIAS:.+]] = memref.alloca() : memref<16xi32>
// CHECK: linalg.fill ins(%{{.*}} : i32) outs(%[[BIAS]] : memref<16xi32>)
// CHECK-NOT: linalg.generic
// CHECK: gemmini.tile_conv {{.*}}act = 1 : i64{{.*}}strided<[{{.*}}, 640, 16, 1], offset: 656>
// CHECK-NOT: linalg.generic
func.func @no_bias_and_no_division(%x: memref<34x34x16xi8>, %w: memref<3x3x16x16xi8>,
    %dst: memref<40x40x16xi8>) {
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 0 : i32
  %si = arith.constant 6.250000e-02 : f32
  %zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  %acc = memref.alloca() : memref<32x32x16xi32>
  linalg.fill ins(%c0 : i32) outs(%acc : memref<32x32x16xi32>)
  linalg.generic {indexing_maps = [#in, #filter, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : memref<34x34x16xi8>, memref<3x3x16x16xi8>) outs(%acc : memref<32x32x16xi32>) {
  ^bb0(%i: i8, %f: i8, %o: i32):
    %0 = arith.extsi %i : i8 to i32
    %1 = arith.extsi %f : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %o, %2 : i32
    linalg.yield %3 : i32
  }
  %slice = memref.subview %dst[1, 1, 0] [32, 32, 16] [1, 1, 1]
      : memref<40x40x16xi8> to memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%acc : memref<32x32x16xi32>)
      outs(%slice : memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>) {
  ^bb0(%i: i32, %o: i8):
    %1 = arith.sitofp %i : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    %9 = arith.cmpi sgt, %8, %c0_i8 : i8
    %10 = arith.select %9, %8, %c0_i8 : i8
    linalg.yield %10 : i8
  }
  return
}

// The accumulator starts at 37, so the bias becomes bias + 37.
// CHECK-LABEL: func.func @accumulator_start
// CHECK: %[[START:.+]] = arith.constant 37 : i32
// CHECK: %[[BIAS:.+]] = memref.alloca() : memref<16xi32>
// CHECK: linalg.generic {{.*}}outs(%[[BIAS]] : memref<16xi32>)
// CHECK:   arith.addi %{{.*}}, %[[START]] : i32
// CHECK: gemmini.tile_conv
// CHECK-NOT: linalg.generic
func.func @accumulator_start(%x: memref<34x34x16xi8>, %w: memref<3x3x16x16xi8>,
    %bias: memref<16xi32>, %dst: memref<40x40x16xi8>) {
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 37 : i32
  %si = arith.constant 6.250000e-02 : f32
  %zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  %acc = memref.alloca() : memref<32x32x16xi32>
  linalg.fill ins(%c0 : i32) outs(%acc : memref<32x32x16xi32>)
  linalg.generic {indexing_maps = [#in, #filter, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : memref<34x34x16xi8>, memref<3x3x16x16xi8>) outs(%acc : memref<32x32x16xi32>) {
  ^bb0(%i: i8, %f: i8, %o: i32):
    %0 = arith.extsi %i : i8 to i32
    %1 = arith.extsi %f : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %o, %2 : i32
    linalg.yield %3 : i32
  }
  %slice = memref.subview %dst[1, 1, 0] [32, 32, 16] [1, 1, 1]
      : memref<40x40x16xi8> to memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>
  linalg.generic {indexing_maps = [#id, #bias, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%acc, %bias : memref<32x32x16xi32>, memref<16xi32>)
      outs(%slice : memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>) {
  ^bb0(%i: i32, %b: i32, %o: i8):
    %0 = arith.addi %i, %b : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %4 = math.roundeven %2 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    %9 = arith.cmpi sgt, %8, %c0_i8 : i8
    %10 = arith.select %9, %8, %c0_i8 : i8
    linalg.yield %10 : i8
  }
  return
}

// CHECK-LABEL: func.func @per_pixel_bias
// CHECK-NOT: gemmini.tile_conv
// CHECK: return
func.func @per_pixel_bias(%x: memref<34x34x16xi8>, %w: memref<3x3x16x16xi8>,
    %b: memref<32x32x16xi32>, %dst: memref<40x40x16xi8>) {
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 0 : i32
  %si = arith.constant 6.250000e-02 : f32
  %so = arith.constant 4.000000e+00 : f32
  %zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  %acc = memref.alloca() : memref<32x32x16xi32>
  linalg.fill ins(%c0 : i32) outs(%acc : memref<32x32x16xi32>)
  linalg.generic {indexing_maps = [#in, #filter, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : memref<34x34x16xi8>, memref<3x3x16x16xi8>) outs(%acc : memref<32x32x16xi32>) {
  ^bb0(%i: i8, %f: i8, %o: i32):
    %0 = arith.extsi %i : i8 to i32
    %1 = arith.extsi %f : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %o, %2 : i32
    linalg.yield %3 : i32
  }
  %slice = memref.subview %dst[1, 1, 0] [32, 32, 16] [1, 1, 1]
      : memref<40x40x16xi8> to memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%acc, %b : memref<32x32x16xi32>, memref<32x32x16xi32>)
      outs(%slice : memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>) {
  ^bb0(%i: i32, %bi: i32, %o: i8):
    %0 = arith.addi %i, %bi : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %3 = arith.divf %2, %so : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    %9 = arith.cmpi sgt, %8, %c0_i8 : i8
    %10 = arith.select %9, %8, %c0_i8 : i8
    linalg.yield %10 : i8
  }
  return
}

// CHECK-LABEL: func.func @kernel_3x5
// CHECK-NOT: gemmini.tile_conv
// CHECK: return
func.func @kernel_3x5(%x: memref<34x36x16xi8>, %w: memref<3x5x16x16xi8>,
    %b: memref<16xi32>, %dst: memref<40x40x16xi8>) {
  %c0_i8 = arith.constant 0 : i8
  %c0 = arith.constant 0 : i32
  %si = arith.constant 6.250000e-02 : f32
  %so = arith.constant 4.000000e+00 : f32
  %zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant -1.280000e+02 : f32
  %hi = arith.constant 1.270000e+02 : f32
  %acc = memref.alloca() : memref<32x32x16xi32>
  linalg.fill ins(%c0 : i32) outs(%acc : memref<32x32x16xi32>)
  linalg.generic {indexing_maps = [#in, #filter, #out],
      iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : memref<34x36x16xi8>, memref<3x5x16x16xi8>) outs(%acc : memref<32x32x16xi32>) {
  ^bb0(%i: i8, %f: i8, %o: i32):
    %0 = arith.extsi %i : i8 to i32
    %1 = arith.extsi %f : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %o, %2 : i32
    linalg.yield %3 : i32
  }
  %slice = memref.subview %dst[1, 1, 0] [32, 32, 16] [1, 1, 1]
      : memref<40x40x16xi8> to memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>
  linalg.generic {indexing_maps = [#id, #bias, #id], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%acc, %b : memref<32x32x16xi32>, memref<16xi32>)
      outs(%slice : memref<32x32x16xi8, strided<[640, 16, 1], offset: 656>>) {
  ^bb0(%i: i32, %bi: i32, %o: i8):
    %0 = arith.addi %i, %bi : i32
    %1 = arith.sitofp %0 : i32 to f32
    %2 = arith.mulf %1, %si : f32
    %3 = arith.divf %2, %so : f32
    %4 = math.roundeven %3 : f32
    %5 = arith.addf %4, %zp : f32
    %6 = arith.maximumf %5, %lo : f32
    %7 = arith.minimumf %6, %hi : f32
    %8 = arith.fptosi %7 : f32 to i8
    %9 = arith.cmpi sgt, %8, %c0_i8 : i8
    %10 = arith.select %9, %8, %c0_i8 : i8
    linalg.yield %10 : i8
  }
  return
}
