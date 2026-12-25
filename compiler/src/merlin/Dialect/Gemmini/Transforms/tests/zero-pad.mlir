// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' | FileCheck %s --check-prefix=PRE
// RUN: iree-opt %s --split-input-file --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(merlin-gemmini-legalize-for-llvm-export))' | FileCheck %s --check-prefix=ISA

// PRE-LABEL: func.func @pad_becomes_one_loop
//       PRE:   %[[IMAGE:.+]] = iree_tensor_ext.compute_barrier.start
//       PRE:   linalg.generic {{.*}} outs(%{{.+}} : tensor<861184xi8>) attrs = {gemmini.zero_pad = array<i64: 1, 1, 58, 58>}
//       PRE:     tensor.extract %[[IMAGE]][{{.*}}] : tensor<4x56x56x64xi8>
//       PRE:   tensor.expand_shape {{.*}} : tensor<861184xi8> into tensor<4x58x58x64xi8>
//   PRE-NOT:   tensor.pad
func.func @pad_becomes_one_loop(%a: tensor<4x56x56x64xi8>) -> tensor<4x58x58x64xi8> {
  %z = arith.constant 0 : i8
  %0 = tensor.pad %a low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %z : i8
  } : tensor<4x56x56x64xi8> to tensor<4x58x58x64xi8>
  return %0 : tensor<4x58x58x64xi8>
}

// -----

// ISA-LABEL: func.func @stores_four_borders_and_copies_image
//   ISA-NOT:   linalg.
//       ISA:   llvm.inline_asm{{.*}}"fence"
//       ISA:   %[[NULL:.+]] = arith.constant 0 : i64
//       ISA:   gemmini.intr.mvin %[[NULL]],
// ISA-COUNT-4:   gemmini.intr.mvout %
//   ISA-NOT:   gemmini.intr.mvout %
//       ISA:   gemmini.intr.mvin %
//       ISA:   gemmini.intr.mvout %
//       ISA:   llvm.inline_asm{{.*}}"fence"
//   ISA-NOT:   linalg.
//       ISA:   return
func.func @stores_four_borders_and_copies_image(%image: memref<16x2x16xi8>, %o: memref<1216xi8>) {
  linalg.generic {indexing_maps = [affine_map<(i) -> (i)>], iterator_types = ["parallel"]} outs(%o : memref<1216xi8>) attrs = {gemmini.zero_pad = array<i64: 1, 1, 19, 4>} {
  ^bb0(%out: i8):
    %c0 = arith.constant 0 : index
    %x = memref.load %image[%c0, %c0, %c0] : memref<16x2x16xi8>
    linalg.yield %x : i8
  }
  return
}
