// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline='builtin.module(iree-llvmcpu-select-lowering-strategy)' | FileCheck %s

// Without vector registers, a 4x4 tile keeps its 16 sums in the 32 FP registers.
// CHECK-LABEL: func.func @scalar_riscv
//       CHECK:   linalg.matmul {{.*}}vector_common_parallel = [4, 4, 0]
func.func @scalar_riscv(%a: tensor<16x256xf32>, %b: tensor<256x128xf32>, %o: tensor<16x128xf32>) -> tensor<16x128xf32> attributes {hal.executable.target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c", data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128", native_vector_size = 8 : i64, target_triple = "riscv64-unknown-unknown-eabi-elf"}>} {
  %0 = linalg.matmul ins(%a, %b : tensor<16x256xf32>, tensor<256x128xf32>) outs(%o : tensor<16x128xf32>) -> tensor<16x128xf32>
  return %0 : tensor<16x128xf32>
}

// -----

// One row over weights stored by k reads whole 16-float cache lines.
// CHECK-LABEL: func.func @one_row
//       CHECK:   linalg.matmul {{.*}}vector_common_parallel = [1, 16, 0]
func.func @one_row(%a: tensor<1x256xf32>, %b: tensor<256x128xf32>, %o: tensor<1x128xf32>) -> tensor<1x128xf32> attributes {hal.executable.target = #hal.executable.target<"llvm-cpu", "embedded-elf-riscv_64", {cpu_features = "+m,+a,+f,+d,+c", data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128", native_vector_size = 8 : i64, target_triple = "riscv64-unknown-unknown-eabi-elf"}>} {
  %0 = linalg.matmul ins(%a, %b : tensor<1x256xf32>, tensor<256x128xf32>) outs(%o : tensor<1x128xf32>) -> tensor<1x128xf32>
  return %0 : tensor<1x128xf32>
}
