module {
  func.func @main(%a0: !torch.vtensor<[1,12,1024,64],f32>, %a1: !torch.vtensor<[1,12,1024,64],f32>, %a2: !torch.vtensor<[1,12,1024,64],f32>, %a3: !torch.vtensor<[1,1,1024,1024],f32>) -> !torch.vtensor<[1,12,1024,64],f32> {
    %a4 = torch.constant.float 0.000000e+00
    %a5 = torch.constant.bool false
    %a6 = torch.constant.float 1.250000e-01
    %a7 = torch.constant.bool false
    %r = torch.aten.scaled_dot_product_attention %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7 : !torch.vtensor<[1,12,1024,64],f32>, !torch.vtensor<[1,12,1024,64],f32>, !torch.vtensor<[1,12,1024,64],f32>, !torch.vtensor<[1,1,1024,1024],f32>, !torch.float, !torch.bool, !torch.float, !torch.bool -> !torch.vtensor<[1,12,1024,64],f32>
    return %r : !torch.vtensor<[1,12,1024,64],f32>
  }
}
