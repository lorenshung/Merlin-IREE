// RUN: iree-opt --iree-plugin=gemmini --split-input-file --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export))' %s | FileCheck %s

#in = affine_map<(h, w, c, y, x) -> (h * 2 + y, w * 2 + x, c)>
#window = affine_map<(h, w, c, y, x) -> (y, x)>
#out = affine_map<(h, w, c, y, x) -> (h, w, c)>

// One bank of the accumulator holds 512 of the 9 x 57 rows, so a tile has 3 x 28
// outputs. The second tile of each pair uses the other bank.
// CHECK-LABEL: func.func @pool
//   CHECK-NOT:   linalg.
//       CHECK:   llvm.inline_asm{{.*}}"fence"
//       CHECK:   gemmini.intr.config
//       CHECK:   gemmini.intr.mvin %
//       CHECK:   gemmini.intr.mvout %
//       CHECK:   gemmini.intr.mvin %
//       CHECK:   gemmini.intr.mvout %
//       CHECK:   llvm.inline_asm{{.*}}"fence"
//   CHECK-NOT:   linalg.
func.func @pool(%image: memref<57x57x32xi8>, %window: memref<3x3xi8>, %o: memref<28x28x32xi8>) {
  %low = arith.constant -128 : i8
  linalg.fill ins(%low : i8) outs(%o : memref<28x28x32xi8>)
  linalg.generic {indexing_maps = [#in, #window, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%image, %window : memref<57x57x32xi8>, memref<3x3xi8>) outs(%o : memref<28x28x32xi8>) {
  ^bb0(%x: i8, %w: i8, %acc: i8):
    %0 = arith.maxsi %acc, %x : i8
    linalg.yield %0 : i8
  }
  return
}

// -----

#in = affine_map<(h, w, c, y, x) -> (h * 2 + y, w * 2 + x, c)>
#window = affine_map<(h, w, c, y, x) -> (y, x)>
#out = affine_map<(h, w, c, y, x) -> (h, w, c)>

// The start value 0 is part of the result, and Gemmini does not add it.
// CHECK-LABEL: func.func @starts_at_zero
//       CHECK:   linalg.generic
//   CHECK-NOT:   gemmini.intr
func.func @starts_at_zero(%image: memref<57x57x32xi8>, %window: memref<3x3xi8>, %o: memref<28x28x32xi8>) {
  %zero = arith.constant 0 : i8
  linalg.fill ins(%zero : i8) outs(%o : memref<28x28x32xi8>)
  linalg.generic {indexing_maps = [#in, #window, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%image, %window : memref<57x57x32xi8>, memref<3x3xi8>) outs(%o : memref<28x28x32xi8>) {
  ^bb0(%x: i8, %w: i8, %acc: i8):
    %0 = arith.maxsi %acc, %x : i8
    linalg.yield %0 : i8
  }
  return
}

// -----

#in = affine_map<(h, w, c, y, x) -> (h * 4 + y, w * 4 + x, c)>
#window = affine_map<(h, w, c, y, x) -> (y, x)>
#out = affine_map<(h, w, c, y, x) -> (h, w, c)>

// The size field of a pooled store holds at most 3.
// CHECK-LABEL: func.func @window_of_four
//       CHECK:   linalg.generic
//   CHECK-NOT:   gemmini.intr
func.func @window_of_four(%image: memref<56x56x32xi8>, %window: memref<4x4xi8>, %o: memref<14x14x32xi8>) {
  %low = arith.constant -128 : i8
  linalg.fill ins(%low : i8) outs(%o : memref<14x14x32xi8>)
  linalg.generic {indexing_maps = [#in, #window, #out], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]} ins(%image, %window : memref<56x56x32xi8>, memref<4x4xi8>) outs(%o : memref<14x14x32xi8>) {
  ^bb0(%x: i8, %w: i8, %acc: i8):
    %0 = arith.maxsi %acc, %x : i8
    linalg.yield %0 : i8
  }
  return
}
