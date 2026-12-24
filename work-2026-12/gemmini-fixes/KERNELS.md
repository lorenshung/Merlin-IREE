# Kernel cycles, October compiler vs fixed

Warm Rocket cycles on the local U250, one run each. These predate the latest speedups. [F2.md](F2.md) has current numbers. No suffix is variant A (raw i32 output). `_B` is requantized to i8. `res_` adds the i8 shortcut. `nconv_` is a native `linalg.conv_2d` at batch 1.

All 40 kernels match NumPy bit for bit. The final compiler generates the same assembly for this suite as the build that ran.

```
kernel                         October         Fixed    Gain
gemm_512_512_512             5,416,129     3,773,495    1.44x
gemm_12544_256_64           14,856,754    11,154,606    1.33x
gemm_12544_64_256           51,014,475    46,122,190    1.11x
gemm_3136_512_128            8,659,883     5,790,816    1.50x
gemm_3136_128_512           26,961,077    23,247,431    1.16x
gemm_784_256_1024           15,036,861    12,007,805    1.25x
conv_56_64                 117,917,209   114,080,500    1.03x
conv_28_128                 66,452,168    58,230,628    1.14x
conv_14_256                 38,957,517    30,129,816    1.29x
att_qk_perhead                 200,446       209,570    0.96x
att_pv_perhead                 441,821       407,642    1.08x
att_qk_bmm                   7,192,568       221,947   32.41x
att_pv_bmm                   9,993,545       489,247   20.43x
mm_down                      8,854,115     3,859,613    2.29x
mm_gu                        9,019,533     3,990,307    2.26x
mm_o                         3,554,903     1,435,449    2.48x
mm_qkv                       4,127,771     1,765,373    2.34x
mm_lm                       26,456,216    14,445,940    1.83x
gemm_512_512_512_B           2,257,729       887,714    2.54x
gemm_12544_256_64_B          4,777,448     1,877,452    2.54x
gemm_12544_64_256_B         10,778,375     5,247,218    2.05x
gemm_3136_512_128_B          3,584,908     1,373,594    2.61x
gemm_3136_128_512_B          6,559,417     2,928,036    2.24x
gemm_784_256_1024_B          4,521,122     1,857,022    2.43x
mm_down_B                    8,485,222     3,584,239    2.37x
mm_gu_B                      7,845,127     2,975,654    2.64x
mm_o_B                       3,187,044     1,122,364    2.84x
fc7_49_512_2048_B           30,533,565       414,054   73.74x
sq7_49_2048_512_B           29,283,364       435,238   67.28x
odd_196_256_1000_B           5,322,379       432,052   12.32x
res_3136_64_256            118,148,636    73,676,279    1.60x
res_784_128_512             59,283,206    36,754,438    1.61x
res_196_256_1024            31,809,457    18,433,676    1.73x
res_49_512_2048             45,286,351     9,404,465    4.82x
nconv_56_64_B                        -     2,149,733
nconv_56_64_relu_B                   -     2,141,906
nconv_28_128_relu_B                  -     1,351,694
nconv_14_256_relu_B                  -     1,098,949
nconv_56_128_s2_relu_B               -     3,885,174
nconv_28_128_nobias_B                -    12,803,615
```

`att_qk_perhead` is 4.6% slower than October. `nconv_28_128_nobias_B` was slow in this build because a convolution without a bias took the matmul path. It now uses the convolution loop and takes 864,910 cycles on the U250, against 2,683,187 for the build just before that change.
