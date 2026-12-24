// RUN: iree-opt --iree-plugin=gemmini --pass-pipeline='builtin.module(func.func(gemmini-preprocess))' %s | FileCheck %s

// CHECK-LABEL: func.func @small_batches
//       CHECK:   linalg.batch_matmul
func.func @small_batches(%a: tensor<2x64x80xi8>, %b: tensor<2x80x64xi8>, %init: tensor<2x64x64xi32>) -> tensor<2x64x64xi32> {
  %0 = linalg.batch_matmul ins(%a, %b : tensor<2x64x80xi8>, tensor<2x80x64xi8>) outs(%init : tensor<2x64x64xi32>) -> tensor<2x64x64xi32>
  return %0 : tensor<2x64x64xi32>
}

// CHECK-LABEL: func.func @large_batches
//   CHECK-NOT:   linalg.batch_matmul
// CHECK-COUNT-2: linalg.matmul ins({{.*}} : tensor<65x80xi8>, tensor<80x64xi8>)
func.func @large_batches(%a: tensor<2x65x80xi8>, %b: tensor<2x80x64xi8>, %init: tensor<2x65x64xi32>) -> tensor<2x65x64xi32> {
  %0 = linalg.batch_matmul ins(%a, %b : tensor<2x65x80xi8>, tensor<2x80x64xi8>) outs(%init : tensor<2x65x64xi32>) -> tensor<2x65x64xi32>
  return %0 : tensor<2x65x64xi32>
}

// CHECK-LABEL: func.func @unrolled
//  CHECK-SAME:   %[[A:[a-z0-9]+]]: tensor<2x16x64xi8>, %[[B:[a-z0-9]+]]: tensor<2x64x16xi8>
//   CHECK-NOT:   linalg.matmul
//       CHECK:   %[[R:.+]] = linalg.batch_matmul ins(%[[A]], %[[B]] :
//       CHECK:   return %[[R]]
func.func @unrolled(%a: tensor<2x16x64xi8>, %b: tensor<2x64x16xi8>) -> tensor<2x16x16xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<16x16xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
  %out = tensor.empty() : tensor<2x16x16xi32>
  %a0 = tensor.extract_slice %a[0, 0, 0] [1, 16, 64] [1, 1, 1] : tensor<2x16x64xi8> to tensor<16x64xi8>
  %b0 = tensor.extract_slice %b[0, 0, 0] [1, 64, 16] [1, 1, 1] : tensor<2x64x16xi8> to tensor<64x16xi8>
  %0 = linalg.matmul ins(%a0, %b0 : tensor<16x64xi8>, tensor<64x16xi8>) outs(%init : tensor<16x16xi32>) -> tensor<16x16xi32>
  %1 = tensor.insert_slice %0 into %out[0, 0, 0] [1, 16, 16] [1, 1, 1] : tensor<16x16xi32> into tensor<2x16x16xi32>
  %a1 = tensor.extract_slice %a[1, 0, 0] [1, 16, 64] [1, 1, 1] : tensor<2x16x64xi8> to tensor<16x64xi8>
  %b1 = tensor.extract_slice %b[1, 0, 0] [1, 64, 16] [1, 1, 1] : tensor<2x64x16xi8> to tensor<64x16xi8>
  %2 = linalg.matmul ins(%a1, %b1 : tensor<16x64xi8>, tensor<64x16xi8>) outs(%init : tensor<16x16xi32>) -> tensor<16x16xi32>
  %3 = tensor.insert_slice %2 into %1[1, 0, 0] [1, 16, 16] [1, 1, 1] : tensor<16x16xi32> into tensor<2x16x16xi32>
  return %3 : tensor<2x16x16xi32>
}

// CHECK-LABEL: func.func @unrolled_into_other_batches
//   CHECK-NOT:   linalg.batch_matmul
// CHECK-COUNT-2: linalg.matmul
func.func @unrolled_into_other_batches(%a: tensor<2x16x64xi8>, %b: tensor<2x64x16xi8>) -> tensor<2x16x16xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<16x16xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
  %out = tensor.empty() : tensor<2x16x16xi32>
  %a0 = tensor.extract_slice %a[0, 0, 0] [1, 16, 64] [1, 1, 1] : tensor<2x16x64xi8> to tensor<16x64xi8>
  %b0 = tensor.extract_slice %b[0, 0, 0] [1, 64, 16] [1, 1, 1] : tensor<2x64x16xi8> to tensor<64x16xi8>
  %0 = linalg.matmul ins(%a0, %b0 : tensor<16x64xi8>, tensor<64x16xi8>) outs(%init : tensor<16x16xi32>) -> tensor<16x16xi32>
  %1 = tensor.insert_slice %0 into %out[1, 0, 0] [1, 16, 16] [1, 1, 1] : tensor<16x16xi32> into tensor<2x16x16xi32>
  %a1 = tensor.extract_slice %a[1, 0, 0] [1, 16, 64] [1, 1, 1] : tensor<2x16x64xi8> to tensor<16x64xi8>
  %b1 = tensor.extract_slice %b[1, 0, 0] [1, 64, 16] [1, 1, 1] : tensor<2x64x16xi8> to tensor<64x16xi8>
  %2 = linalg.matmul ins(%a1, %b1 : tensor<16x64xi8>, tensor<64x16xi8>) outs(%init : tensor<16x16xi32>) -> tensor<16x16xi32>
  %3 = tensor.insert_slice %2 into %1[0, 0, 0] [1, 16, 16] [1, 1, 1] : tensor<16x16xi32> into tensor<2x16x16xi32>
  return %3 : tensor<2x16x16xi32>
}
