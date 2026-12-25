# Kernel cycles and use of Gemmini, October compiler and now

Warm Rocket cycles on the local U250. October's column is one job, the others are one warm call. All 40 kernels match NumPy bit for bit on the U250 in both setups. [F2.md](F2.md) has the same comparison on AWS F2 for the canonical kernels.

"Use" is the kernel's int8 multiplies divided by its cycles and by 256, the most a 16x16 Gemmini can do per cycle.

No suffix is variant A, raw i32 output. `_B` is variant B, requantized to i8. `res_` adds the i8 shortcut with exact rounding. `nconv_` is a native `linalg.conv_2d` at batch 1.

"Now" uses IREE's default runtime. "Merlin's setup" is what Merlin's harness does: the caller owns the output buffer, nothing prints between calls, and no interpreter runs. It uses `--iree-execution-model=inline-dynamic --output-format=vm-c`. The six `nconv_` kernels take 7% to 10% fewer cycles in it.

| kernel | October | now | gain | October use | use now | now, Merlin's setup |
|---|---|---|---|---|---|---|
| gemm_512_512_512 | 5,416,129 | 602,633 | 9.0x | 9.7% | 87.0% | 568,655 |
| gemm_12544_256_64 | 14,855,721 | 949,334 | 15.6x | 5.4% | 84.6% | 908,475 |
| gemm_12544_64_256 | 51,001,729 | 1,791,133 | 28.5x | 1.6% | 44.8% | 1,748,734 |
| gemm_3136_512_128 | 8,659,149 | 883,524 | 9.8x | 9.3% | 90.9% | 839,235 |
| gemm_3136_128_512 | 26,960,215 | 938,681 | 28.7x | 3.0% | 85.5% | 894,436 |
| gemm_784_256_1024 | 15,038,199 | 895,737 | 16.8x | 5.3% | 89.6% | 863,193 |
| conv_56_64 | 117,917,578 | 2,527,524 | 46.7x | 1.5% | 71.5% | 2,485,339 |
| conv_28_128 | 66,456,535 | 2,410,854 | 27.6x | 2.7% | 74.9% | 2,357,896 |
| conv_14_256 | 38,957,027 | 3,415,240 | 11.4x | 4.6% | 52.9% | 3,385,406 |
| att_qk_perhead | 200,408 | 53,442 | 3.8x | 1.0% | 3.8% | 24,119 |
| att_pv_perhead | 441,821 | 57,274 | 7.7x | 0.5% | 3.6% | 28,861 |
| att_qk_bmm | 7,192,580 | 50,912 | 141.3x | 0.0% | 4.0% | 22,605 |
| att_pv_bmm | 9,993,139 | 55,022 | 181.6x | 0.0% | 3.7% | 28,513 |
| mm_down | 8,855,279 | 2,059,159 | 4.3x | 8.1% | 35.0% | 2,025,488 |
| mm_gu | 9,021,175 | 2,114,766 | 4.3x | 8.0% | 34.1% | 2,088,824 |
| mm_o | 3,555,057 | 801,004 | 4.4x | 7.4% | 32.7% | 764,714 |
| mm_qkv | 4,127,892 | 996,429 | 4.1x | 7.9% | 32.9% | 966,481 |
| mm_lm | 26,448,799 | 11,202,711 | 2.4x | 1.0% | 2.3% | 11,171,981 |
| gemm_512_512_512_B | 2,257,380 | 596,391 | 3.8x | 23.2% | 87.9% | 556,612 |
| gemm_12544_256_64_B | 4,780,169 | 876,053 | 5.5x | 16.8% | 91.6% | 836,773 |
| gemm_12544_64_256_B | 10,778,375 | 900,326 | 12.0x | 7.4% | 89.2% | 853,660 |
| gemm_3136_512_128_B | 3,587,014 | 877,511 | 4.1x | 22.4% | 91.5% | 835,642 |
| gemm_3136_128_512_B | 6,559,950 | 893,050 | 7.3x | 12.2% | 89.9% | 849,094 |
| gemm_784_256_1024_B | 4,521,434 | 876,564 | 5.2x | 17.8% | 91.6% | 834,786 |
| mm_down_B | 8,486,669 | 2,048,697 | 4.1x | 8.5% | 35.2% | 2,007,894 |
| mm_gu_B | 7,845,053 | 2,078,591 | 3.8x | 9.2% | 34.7% | 2,043,516 |
| mm_o_B | 3,188,208 | 789,391 | 4.0x | 8.2% | 33.2% | 747,938 |
| fc7_49_512_2048_B | 30,533,565 | 332,497 | 91.8x | 0.7% | 60.4% | 290,318 |
| sq7_49_2048_512_B | 29,283,364 | 331,470 | 88.3x | 0.7% | 60.5% | 289,659 |
| odd_196_256_1000_B | 5,322,379 | 268,471 | 19.8x | 3.7% | 73.0% | 235,638 |
| res_3136_64_256 | 118,148,636 | 12,408,052 | 9.5x | 0.2% | 1.6% | 12,360,069 |
| res_784_128_512 | 59,283,206 | 6,278,226 | 9.4x | 0.3% | 3.2% | 6,263,486 |
| res_196_256_1024 | 31,809,457 | 3,310,325 | 9.6x | 0.6% | 6.1% | 3,304,632 |
| res_49_512_2048 | 45,286,351 | 1,865,108 | 24.3x | 0.4% | 10.8% | 1,865,237 |
| nconv_56_64_B | - | 602,439 | - | - | 75.0% | 561,409 |
| nconv_56_64_relu_B | - | 601,224 | - | - | 75.1% | 561,444 |
| nconv_28_128_relu_B | - | 566,341 | - | - | 79.7% | 523,823 |
| nconv_14_256_relu_B | - | 565,157 | - | - | 79.9% | 509,059 |
| nconv_56_128_s2_relu_B | - | 652,473 | - | - | 69.2% | 604,561 |
| nconv_28_128_nobias_B | - | 567,221 | - | - | 79.6% | 525,483 |

Variant A cannot use Gemmini's convolution loop, which only stores i8. A raw i32 result runs as one matmul per output row and filter row, and Gemmini reads the windows from the image.

The convolution rows are from the pull request that moved their windows and padding to Gemmini. The other rows are from the one before it and compile to the same code.

| kernel | Rocket gathers and pads | Gemmini reads and pads | gain |
|---|---|---|---|
| conv_56_64 | 20,666,746 | 2,527,524 | 8.2x |
| conv_28_128 | 10,631,530 | 2,410,854 | 4.4x |
| conv_14_256 | 6,148,144 | 3,415,240 | 1.8x |
| nconv_56_64_B | 1,137,994 | 602,439 | 1.9x |
| nconv_56_64_relu_B | 1,126,342 | 601,224 | 1.9x |
| nconv_28_128_relu_B | 848,400 | 566,341 | 1.5x |
| nconv_14_256_relu_B | 829,457 | 565,157 | 1.5x |
| nconv_56_128_s2_relu_B | 2,052,566 | 652,473 | 3.1x |
| nconv_28_128_nobias_B | 851,679 | 567,221 | 1.5x |

## The attention kernels

Each attention kernel is 32 heads of 16,384 multiplies, so the fixed cost of calling an IREE function matters more than Gemmini. All heads run in one dispatch. Cycles are the U250's first warm call.

| kernel | Before the batch loop | First version of the batch loop | Now, default runtime | Now, Merlin's setup |
|---|---|---|---|---|
| att_qk_perhead | 137,019 | 58,833 | 53,442 | 24,119 |
| att_pv_perhead | 138,186 | 62,444 | 57,274 | 28,861 |
| att_qk_bmm | 156,971 | 54,324 | 50,912 | 22,605 |
| att_pv_bmm | 225,573 | 58,158 | 55,022 | 28,513 |

The call was 58,833 cycles for `att_qk_perhead`, and Gemmini's dispatch was 7,936 of them. Three things reduce the rest:

- **Execution model.** `--iree-execution-model=inline-dynamic` calls dispatches directly, without command buffers or fences. A call drops from 28,400 to 17,100 instructions.
- **Host code in C.** `--output-format=vm-c` compiles the code around the dispatches, so nothing is interpreted. A call drops to 11,100 instructions.
- **Caller's output buffer.** `iree.abi.output` makes IREE write into a buffer the caller owns, as Merlin's kernels do. `match.py` adds it to a suite.

The 10,700 instructions left are spread over argument checks and reference counts. No single function stands out.

The inline execution model does not compile ResNet (`failed to legalize operation 'hal.devices.get'`), so whole models use the default runtime.

## Int8 matmul shapes from SmolVLA and TinyLlama

Raw i32 output, U250, first warm call. "Line-aligned" is the first tile rule of this pull request. "Now" picks tiles with a cost model.

| MxKxN | Before | Line-aligned | Now | Change from before | Use now |
|---|---|---|---|---|---|
| 1024x768x768 | 2,568,142 | 2,700,843 | 2,462,557 | -4.1% | 95.8% |
| 1024x768x3072 | 11,564,749 | 10,548,805 | 9,598,973 | -17.0% | 98.3% |
| 241x960x320 | 446,690 | 468,496 | 379,836 | -15.0% | 76.1% |
| 241x960x960 | 1,272,937 | 1,258,256 | 1,002,816 | -21.2% | 86.5% |
| 241x960x2560 | 3,406,273 | 3,235,349 | 2,547,611 | -25.2% | 90.8% |
| 50x720x2048 | 481,300 | 451,828 | 441,549 | -8.3% | 65.2% |
| 50x720x960 | 255,418 | 249,194 | 240,989 | -5.6% | 56.0% |
| 50x720x320 | 120,622 | 116,514 | 110,175 | -8.7% | 40.8% |
| 50x2048x720 | 501,891 | 502,230 | 446,044 | -11.1% | 64.6% |
| 241x320x320 | 176,520 | 170,067 | 162,285 | -8.1% | 59.4% |
| 16x2048x256 | 145,211 | 126,837 | 117,204 | -19.3% | 28.0% |
| 16x2048x2048 | 1,107,265 | 824,189 | 799,646 | -27.8% | 32.8% |

The line-aligned rule slowed down two of these shapes by 5% and `conv_28_128` by 1.4%. It made tiles uneven, and Gemmini loads one tile while it computes the one before, so an uneven tile leaves it waiting. The model weighs loads, stores and compute per tile. Its weights were fitted to 240 tiles of 21 matmuls timed on the U250, and its pick is within 1.7% of the fastest tile on all 21. `scripts/kern/tiles/` has the measurements and the fit. `MERLIN_GEMMINI_TILE_OVERRIDE` and `sweep.sh` time other tiles.
