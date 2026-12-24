# Kernel cycles and use of Gemmini, October compiler and now

Warm Rocket cycles on the local U250. October's column is one job, the other is one warm call of the final build. All 40 kernels match NumPy bit for bit on the U250. [F2.md](F2.md) has the same comparison on AWS F2 for the canonical kernels.

"Use" is the kernel's int8 multiplies divided by its cycles and by 256, the most a 16x16 Gemmini can do per cycle.

No suffix is variant A, raw i32 output. `_B` is variant B, requantized to i8. `res_` adds the i8 shortcut with exact rounding. `nconv_` is a native `linalg.conv_2d` at batch 1.

| kernel | October | now | gain | October use | use now |
|---|---|---|---|---|---|
| gemm_512_512_512 | 5,416,129 | 616,075 | 8.8x | 9.7% | 85.1% |
| gemm_12544_256_64 | 14,855,721 | 958,862 | 15.5x | 5.4% | 83.7% |
| gemm_12544_64_256 | 51,001,729 | 2,012,073 | 25.3x | 1.6% | 39.9% |
| gemm_3136_512_128 | 8,659,149 | 893,317 | 9.7x | 9.3% | 89.9% |
| gemm_3136_128_512 | 26,960,215 | 1,202,646 | 22.4x | 3.0% | 66.8% |
| gemm_784_256_1024 | 15,038,199 | 921,525 | 16.3x | 5.3% | 87.1% |
| conv_56_64 | 117,917,578 | 20,699,720 | 5.7x | 1.5% | 8.7% |
| conv_28_128 | 66,456,535 | 10,916,071 | 6.1x | 2.7% | 16.5% |
| conv_14_256 | 38,957,027 | 6,337,488 | 6.1x | 4.6% | 28.5% |
| att_qk_perhead | 200,408 | 58,833 | 3.4x | 1.0% | 3.5% |
| att_pv_perhead | 441,821 | 62,444 | 7.1x | 0.5% | 3.3% |
| att_qk_bmm | 7,192,580 | 54,324 | 132.4x | 0.0% | 3.8% |
| att_pv_bmm | 9,993,139 | 58,158 | 171.8x | 0.0% | 3.5% |
| mm_down | 8,855,279 | 2,171,710 | 4.1x | 8.1% | 33.2% |
| mm_gu | 9,021,175 | 2,176,345 | 4.1x | 8.0% | 33.1% |
| mm_o | 3,555,057 | 825,474 | 4.3x | 7.4% | 31.8% |
| mm_qkv | 4,127,892 | 1,031,122 | 4.0x | 7.9% | 31.8% |
| mm_lm | 26,448,799 | 11,319,204 | 2.3x | 1.0% | 2.3% |
| gemm_512_512_512_B | 2,257,380 | 604,565 | 3.7x | 23.2% | 86.7% |
| gemm_12544_256_64_B | 4,780,169 | 886,403 | 5.4x | 16.8% | 90.6% |
| gemm_12544_64_256_B | 10,778,375 | 941,535 | 11.4x | 7.4% | 85.3% |
| gemm_3136_512_128_B | 3,587,014 | 887,432 | 4.0x | 22.4% | 90.5% |
| gemm_3136_128_512_B | 6,559,950 | 890,043 | 7.4x | 12.2% | 90.2% |
| gemm_784_256_1024_B | 4,521,434 | 895,658 | 5.0x | 17.8% | 89.6% |
| mm_down_B | 8,486,669 | 2,157,721 | 3.9x | 8.5% | 33.4% |
| mm_gu_B | 7,845,053 | 2,140,022 | 3.7x | 9.2% | 33.7% |
| mm_o_B | 3,188,208 | 814,248 | 3.9x | 8.2% | 32.2% |
| fc7_49_512_2048_B | 30,533,565 | 337,481 | 90.5x | 0.7% | 59.5% |
| sq7_49_2048_512_B | 29,283,364 | 342,109 | 85.6x | 0.7% | 58.7% |
| odd_196_256_1000_B | 5,322,379 | 276,766 | 19.2x | 3.7% | 70.8% |
| res_3136_64_256 | 118,148,636 | 12,427,955 | 9.5x | 0.2% | 1.6% |
| res_784_128_512 | 59,283,206 | 6,301,514 | 9.4x | 0.3% | 3.2% |
| res_196_256_1024 | 31,809,457 | 3,322,824 | 9.6x | 0.6% | 6.0% |
| res_49_512_2048 | 45,286,351 | 1,873,606 | 24.2x | 0.4% | 10.7% |
| nconv_56_64_B | - | 1,149,668 | - | - | 39.3% |
| nconv_56_64_relu_B | - | 1,144,067 | - | - | 39.5% |
| nconv_28_128_relu_B | - | 855,728 | - | - | 52.8% |
| nconv_14_256_relu_B | - | 840,195 | - | - | 53.7% |
| nconv_56_128_s2_relu_B | - | 2,070,635 | - | - | 21.8% |
| nconv_28_128_nobias_B | - | 857,483 | - | - | 52.7% |

Variant A cannot reach full use on the convolutions, because Gemmini's convolution loop only stores i8. A raw i32 result runs as a matmul over gathered windows, and Rocket gathers them.

## The attention kernels

Each attention kernel is 32 heads of 16,384 multiplies. All heads now run in one dispatch, so IREE's cost per dispatch is paid once and not 32 times. What remains is mostly the fixed cost of calling an IREE function, about 30,000 instructions. A traced run separates the two (U250, first warm call):

| kernel | Whole call | Gemmini dispatch | Use inside the dispatch |
|---|---|---|---|
| att_qk_perhead | 59,713 | 7,936 | 25.8% |
| att_pv_perhead | 61,801 | 12,156 | 16.8% |
| att_qk_bmm | 56,939 | 7,601 | 26.9% |
| att_pv_bmm | 59,612 | 11,667 | 17.6% |

Before this change the same calls took 137,019 to 225,573 cycles.

## Int8 matmul shapes from SmolVLA and TinyLlama

Tiles now line up with 64-byte memory lines. Raw i32 output, U250, first warm call. "Before" is the previous build of this branch.

| MxKxN | Before | After | Change | Use after |
|---|---|---|---|---|
| 1024x768x768 | 2,568,142 | 2,700,843 | +5.2% | 87.4% |
| 1024x768x3072 | 11,564,749 | 10,548,805 | -8.8% | 89.5% |
| 241x960x320 | 446,690 | 468,496 | +4.9% | 61.7% |
| 241x960x960 | 1,272,937 | 1,258,256 | -1.2% | 69.0% |
| 241x960x2560 | 3,406,273 | 3,235,349 | -5.0% | 71.5% |
| 50x720x2048 | 481,300 | 451,828 | -6.1% | 63.7% |
| 50x720x960 | 255,418 | 249,194 | -2.4% | 54.2% |
| 50x720x320 | 120,622 | 116,514 | -3.4% | 38.6% |
| 50x2048x720 | 501,891 | 502,230 | +0.1% | 57.3% |
| 241x320x320 | 176,520 | 170,067 | -3.7% | 56.7% |
| 16x2048x256 | 145,211 | 126,837 | -12.7% | 25.8% |
| 16x2048x2048 | 1,107,265 | 824,189 | -25.6% | 31.8% |

Two shapes lose about 5%, and I have not found out why. 1024x768x768 and 1024x768x3072 use the same tile, and only the first got slower.
