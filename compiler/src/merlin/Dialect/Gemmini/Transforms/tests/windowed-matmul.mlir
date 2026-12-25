// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' | FileCheck %s --check-prefix=PRE
// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export))' | FileCheck %s --check-prefix=ISA

#windows = affine_map<(n, h, w, y, x, c) -> (n, h * 2 + y, w * 2 + x, c)>
#id = affine_map<(n, h, w, y, x, c) -> (n, h, w, y, x, c)>

// PRE-LABEL: func.func @raw_result_reads_windows_in_place
//   PRE-NOT:   linalg.matmul
//       PRE:   %[[W:.+]] = tensor.expand_shape %{{.+}} : tensor<144x32xi8> into tensor<3x3x16x32xi8>
//       PRE:   linalg.generic {{.*}}iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]{{.*}} ins(%{{.+}}, %[[W]] : tensor<2x17x17x16xi8>, tensor<3x3x16x32xi8>) outs(%{{.+}} : tensor<2x8x8x32xi32>)
//   PRE-NOT:   linalg.matmul
func.func @raw_result_reads_windows_in_place(%image: tensor<2x17x17x16xi8>, %filter: tensor<144x32xi8>) -> tensor<128x32xi32> {
  %z = arith.constant 0 : i32
  %e = tensor.empty() : tensor<2x8x8x3x3x16xi8>
  %0 = linalg.generic {indexing_maps = [#windows, #id], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%image : tensor<2x17x17x16xi8>) outs(%e : tensor<2x8x8x3x3x16xi8>) {
  ^bb0(%x: i8, %o: i8):
    linalg.yield %x : i8
  } -> tensor<2x8x8x3x3x16xi8>
  %1 = tensor.collapse_shape %0 [[0, 1, 2], [3, 4, 5]] : tensor<2x8x8x3x3x16xi8> into tensor<128x144xi8>
  %2 = tensor.empty() : tensor<128x32xi32>
  %3 = linalg.fill ins(%z : i32) outs(%2 : tensor<128x32xi32>) -> tensor<128x32xi32>
  %4 = linalg.matmul ins(%1, %filter : tensor<128x144xi8>, tensor<144x32xi8>) outs(%3 : tensor<128x32xi32>) -> tensor<128x32xi32>
  return %4 : tensor<128x32xi32>
}

// -----

#windows = affine_map<(n, h, w, y, x, c) -> (n, h * 2 + y, w * 2 + x, c)>
#id = affine_map<(n, h, w, y, x, c) -> (n, h, w, y, x, c)>

// PRE-LABEL: func.func @requantized_stays_matmul
//       PRE:   linalg.matmul
func.func @requantized_stays_matmul(%image: tensor<2x17x17x16xi8>, %filter: tensor<144x32xi8>) -> tensor<128x32xi8> {
  %z = arith.constant 0 : i32
  %scale = arith.constant 0.01 : f32
  %zp = arith.constant 0.0 : f32
  %low = arith.constant -128.0 : f32
  %high = arith.constant 127.0 : f32
  %e = tensor.empty() : tensor<2x8x8x3x3x16xi8>
  %0 = linalg.generic {indexing_maps = [#windows, #id], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%image : tensor<2x17x17x16xi8>) outs(%e : tensor<2x8x8x3x3x16xi8>) {
  ^bb0(%x: i8, %o: i8):
    linalg.yield %x : i8
  } -> tensor<2x8x8x3x3x16xi8>
  %1 = tensor.collapse_shape %0 [[0, 1, 2], [3, 4, 5]] : tensor<2x8x8x3x3x16xi8> into tensor<128x144xi8>
  %2 = tensor.empty() : tensor<128x32xi32>
  %3 = linalg.fill ins(%z : i32) outs(%2 : tensor<128x32xi32>) -> tensor<128x32xi32>
  %4 = linalg.matmul ins(%1, %filter : tensor<128x144xi8>, tensor<144x32xi8>) outs(%3 : tensor<128x32xi32>) -> tensor<128x32xi32>
  %5 = tensor.empty() : tensor<128x32xi8>
  %6 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<128x32xi32>) outs(%5 : tensor<128x32xi8>) {
  ^bb0(%x: i32, %o: i8):
    %7 = arith.sitofp %x : i32 to f32
    %8 = arith.mulf %7, %scale : f32
    %9 = math.roundeven %8 : f32
    %10 = arith.addf %9, %zp : f32
    %11 = arith.maximumf %10, %low : f32
    %12 = arith.minimumf %11, %high : f32
    %13 = arith.fptosi %12 : f32 to i8
    linalg.yield %13 : i8
  } -> tensor<128x32xi8>
  return %6 : tensor<128x32xi8>
}

// -----

#in = affine_map<(h, w, f, y, x, c) -> (h * 2 + y, w * 2 + x, c)>
#w = affine_map<(h, w, f, y, x, c) -> (y, x, c, f)>
#out = affine_map<(h, w, f, y, x, c) -> (h, w, f)>

// ISA-LABEL: func.func @one_matmul_per_filter_row
//   ISA-NOT:   linalg.
//       ISA:   llvm.inline_asm{{.*}}"fence"
//       ISA:   scf.for
//       ISA:     %[[PIXEL_STEP:.+]] = arith.constant 32 : i64
//       ISA:     gemmini.intr.loop_ws.config_strides_ab %[[PIXEL_STEP]],
//       ISA:     gemmini.intr.loop_ws %
// ISA-COUNT-2:   gemmini.intr.loop_ws %
//   ISA-NOT:     gemmini.intr.loop_ws %
//       ISA:   llvm.inline_asm{{.*}}"fence"
//   ISA-NOT:   linalg.
//       ISA:   return
func.func @one_matmul_per_filter_row(%image: memref<17x17x16xi8>, %filter: memref<3x3x16x32xi8>, %o: memref<8x8x32xi32>) {
  %z = arith.constant 0 : i32
  linalg.fill ins(%z : i32) outs(%o : memref<8x8x32xi32>)
  linalg.generic {indexing_maps = [#in, #w, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%image, %filter : memref<17x17x16xi8>, memref<3x3x16x32xi8>) outs(%o : memref<8x8x32xi32>) {
  ^bb0(%x: i8, %f: i8, %acc: i32):
    %0 = arith.extsi %x : i8 to i32
    %1 = arith.extsi %f : i8 to i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %acc, %2 : i32
    linalg.yield %3 : i32
  }
  return
}

// -----

#in = affine_map<(h, w, f, y, x, c) -> (h * 2 + y, w * 2 + x, c)>
#w = affine_map<(h, w, f, y, x, c) -> (y, x, c, f)>
#out = affine_map<(h, w, f, y, x, c) -> (h, w, f)>

// PRE-LABEL: func.func @nonzero_start_stays_matmul
//       PRE:   linalg.matmul
func.func @nonzero_start_stays_matmul(%image: tensor<17x17x16xi8>, %filter: tensor<3x3x16x32xi8>, %init: tensor<8x8x32xi32>) -> tensor<8x8x32xi32> {
  %0 = linalg.generic {indexing_maps = [#in, #w, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%image, %filter : tensor<17x17x16xi8>, tensor<3x3x16x32xi8>) outs(%init : tensor<8x8x32xi32>) {
  ^bb0(%x: i8, %f: i8, %acc: i32):
    %1 = arith.extsi %x : i8 to i32
    %2 = arith.extsi %f : i8 to i32
    %3 = arith.muli %1, %2 : i32
    %4 = arith.addi %acc, %3 : i32
    linalg.yield %4 : i32
  } -> tensor<8x8x32xi32>
  return %0 : tensor<8x8x32xi32>
}
