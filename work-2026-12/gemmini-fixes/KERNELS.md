# Kernel cycles and use of Gemmini, October compiler and now

Warm Rocket cycles on the local U250. October's column is one job, the other is one warm call of the final build. All 40 kernels match NumPy bit for bit on the U250. [F2.md](F2.md) has the same comparison on AWS F2 for the canonical kernels.

"Use" is the kernel's int8 multiplies divided by its cycles and by 256, the most a 16x16 Gemmini can do per cycle.

No suffix is variant A, raw i32 output. `_B` is variant B, requantized to i8. `res_` adds the i8 shortcut with exact rounding. `nconv_` is a native `linalg.conv_2d` at batch 1.

| kernel | October | now | gain | October use | use now |
|---|---|---|---|---|---|
| gemm_512_512_512 | 5,416,129 | 633,830 | 8.5x | 9.7% | 82.7% |
| gemm_12544_256_64 | 14,855,721 | 957,752 | 15.5x | 5.4% | 83.8% |
| gemm_12544_64_256 | 51,001,729 | 2,128,130 | 24.0x | 1.6% | 37.7% |
| gemm_3136_512_128 | 8,659,149 | 925,930 | 9.4x | 9.3% | 86.7% |
| gemm_3136_128_512 | 26,960,215 | 1,241,148 | 21.7x | 3.0% | 64.7% |
| gemm_784_256_1024 | 15,038,199 | 922,923 | 16.3x | 5.3% | 87.0% |
| conv_56_64 | 117,917,578 | 20,696,290 | 5.7x | 1.5% | 8.7% |
| conv_28_128 | 66,456,535 | 10,761,852 | 6.2x | 2.7% | 16.8% |
| conv_14_256 | 38,957,027 | 6,642,657 | 5.9x | 4.6% | 27.2% |
| att_qk_perhead | 200,408 | 137,019 | 1.5x | 1.0% | 1.5% |
| att_pv_perhead | 441,821 | 138,186 | 3.2x | 0.5% | 1.5% |
| att_qk_bmm | 7,192,580 | 156,971 | 45.8x | 0.0% | 1.3% |
| att_pv_bmm | 9,993,139 | 225,573 | 44.3x | 0.0% | 0.9% |
| mm_down | 8,855,279 | 3,567,025 | 2.5x | 8.1% | 20.2% |
| mm_gu | 9,021,175 | 2,890,625 | 3.1x | 8.0% | 24.9% |
| mm_o | 3,555,057 | 1,105,754 | 3.2x | 7.4% | 23.7% |
| mm_qkv | 4,127,892 | 1,345,433 | 3.1x | 7.9% | 24.4% |
| mm_lm | 26,448,799 | 14,040,229 | 1.9x | 1.0% | 1.8% |
| gemm_512_512_512_B | 2,257,380 | 614,969 | 3.7x | 23.2% | 85.3% |
| gemm_12544_256_64_B | 4,780,169 | 886,543 | 5.4x | 16.8% | 90.6% |
| gemm_12544_64_256_B | 10,778,375 | 1,220,651 | 8.8x | 7.4% | 65.8% |
| gemm_3136_512_128_B | 3,587,014 | 905,453 | 4.0x | 22.4% | 88.7% |
| gemm_3136_128_512_B | 6,559,950 | 935,018 | 7.0x | 12.2% | 85.9% |
| gemm_784_256_1024_B | 4,521,434 | 891,392 | 5.1x | 17.8% | 90.1% |
| mm_down_B | 8,486,669 | 3,556,756 | 2.4x | 8.5% | 20.3% |
| mm_gu_B | 7,845,053 | 2,864,167 | 2.7x | 9.2% | 25.2% |
| mm_o_B | 3,188,208 | 1,099,593 | 2.9x | 8.2% | 23.8% |
| fc7_49_512_2048_B | 30,533,565 | 339,143 | 90.0x | 0.7% | 59.2% |
| sq7_49_2048_512_B | 29,283,364 | 413,128 | 70.9x | 0.7% | 48.6% |
| odd_196_256_1000_B | 5,322,379 | 275,794 | 19.3x | 3.7% | 71.1% |
| res_3136_64_256 | 118,148,636 | 12,486,700 | 9.5x | 0.2% | 1.6% |
| res_784_128_512 | 59,283,206 | 6,719,995 | 8.8x | 0.3% | 3.0% |
| res_196_256_1024 | 31,809,457 | 3,529,219 | 9.0x | 0.6% | 5.7% |
| res_49_512_2048 | 45,286,351 | 1,965,089 | 23.0x | 0.4% | 10.2% |
| nconv_56_64_B | - | 1,153,277 | - | - | 39.2% |
| nconv_56_64_relu_B | - | 1,139,178 | - | - | 39.6% |
| nconv_28_128_relu_B | - | 857,044 | - | - | 52.7% |
| nconv_14_256_relu_B | - | 840,341 | - | - | 53.7% |
| nconv_56_128_s2_relu_B | - | 2,069,453 | - | - | 21.8% |
| nconv_28_128_nobias_B | - | 862,116 | - | - | 52.4% |

Variant A cannot reach full use on the convolutions, because Gemmini's convolution loop only stores i8. A raw i32 result runs as a matmul over gathered windows, and Rocket gathers them.

The attention kernels run 32 heads with 16,384 multiplies each, so the fixed cost of each head dominates.
