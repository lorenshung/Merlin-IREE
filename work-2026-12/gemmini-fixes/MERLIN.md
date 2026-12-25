# IREE, Merlin and Gemmini's C library on one FPGA

All numbers here are Rocket cycles on the local U250 with the FPGA image that IREE's runs use, `FireSimGemminiRocketConfig`. They do not compare with F2 cycles.

## ResNet-50 INT8

| | Rounding of shortcut inputs | Cycles | Without input conversion | Use of Gemmini |
|---|---|---|---|---|
| Gemmini's C library | Each input | 30,212,826 | 30,212,826 | 52.9% |
| Merlin | Each input | 37,539,161 | 37,539,161 | 42.5% |
| IREE, `--iree-gemmini-round-residual-operands` | Each input | 41,643,735 | 29,840,541 | 38.4% |
| IREE, default flags | Exact | 130,379,534 | 118,576,340 | 12.3% |
| IREE before Gemmini padded images, rounded | Each input | 50,327,115 | 38,525,603 | 31.7% |
| IREE before Gemmini padded images | Exact | 139,109,679 | 127,311,566 | 11.5% |
| IREE before Gemmini pooled and rounded | Exact | 321,242,571 | not measured | 5.0% |
| IREE, October | Exact | 2,172,224,897 | not measured | 0.7% |

"Use" is 4.089G int8 multiplies divided by the cycles in the first column and by 256.

- **Rounding.** Gemmini's adder rounds each input of a shortcut addition. Merlin and the C library use it. IREE is exact by default, so Rocket adds. Compare IREE to Merlin with the flag on, and report both rows.
- **Input conversion.** IREE's model takes a 3x224x224 fp32 image. Rocket quantizes and transposes it in 11.8M cycles. The first step timed for Merlin and the library is the first convolution, which takes 2.0M cycles, so their input must already be converted. The fourth column leaves that step out. For IREE it subtracts the step as traced in a run of the same build.
- **C library.** Its last layer returned zeros in 0.4M cycles. Merlin's took 3.6M, so expect about 33M for a correct run.
- **Merlin uses the library.** 25 of Merlin's 71 steps call Gemmini's C library.
- **Weights.** All 54 of IREE's weight tensors appear in both of the other binaries. The input image differs.
- **Output.** Both IREE rows are inside the 0.6 tolerance on every logit, with largest errors of 0.21 (exact) and 0.33 (rounded). The reference top class is 701 and IREE's is 892 in both rows, as before this change. The input is synthetic, so the top class says little.
- **Repeat runs.** Two calls of each IREE build are within 0.1% of each other.

With the flag, all 16 shortcut additions run on Gemmini and differ from exact rounding by at most 2. The compiler checks all 65,536 input pairs of each addition and keeps any that differ by more on Rocket. Merlin's 16 additions also differ by at most 2.

### Where IREE's cycles go

Traced with the rounding flag. That run took 41.7M cycles.

| Step | Cycles |
|---|---|
| Input quantize and transpose, Rocket | 11.8M |
| Matmuls | 9.8M |
| Convolutions | 8.8M |
| One bias broadcast, Rocket | 2.9M |
| Shortcut additions | 2.7M |
| Copies of every second pixel for two shortcuts, Rocket | 2.1M |
| Runtime between steps | 1.8M |
| Average pool | 0.8M |
| Max pool | 0.6M |
| Zero padding | 0.4M |

## Kernels

Merlin's column is the best of the schedules I tried for that kernel. IREE's column is the final build in Merlin's setup, described in [KERNELS.md](KERNELS.md).

| kernel | Merlin | schedule | IREE now | Merlin use | IREE use |
|---|---|---|---|---|---|
| gemm_512_512_512 | 3,705,182 | pipelined | 568,655 | 14.2% | 92.2% |
| gemm_12544_256_64 | 6,064,875 | pipelined | 908,475 | 13.2% | 88.4% |
| gemm_12544_64_256 | 7,153,233 | pipelined | 1,748,734 | 11.2% | 45.9% |
| gemm_3136_512_128 | 5,569,391 | pipelined | 839,235 | 14.4% | 95.7% |
| gemm_3136_128_512 | 6,151,552 | pipelined | 894,436 | 13.1% | 89.8% |
| gemm_784_256_1024 | 6,001,329 | pipelined | 863,193 | 13.4% | 93.0% |
| conv_56_64 | 38,635,157 | default (dry3) | 2,485,339 | 4.7% | 72.7% |
| conv_28_128 | 57,713,196 | default (dry3) | 2,357,896 | 3.1% | 76.6% |
| conv_14_256 | 104,630,769 | default (dry3) | 3,385,406 | 1.7% | 53.4% |
| att_pv_perhead | 31,728 | default (dry3) | 28,861 | 6.5% | 7.1% |
| att_qk_perhead | 18,013 | pipelined | 24,119 | 11.4% | 8.5% |
| mm_down | 11,045,124 | pipelined | 2,025,488 | 6.5% | 35.6% |
| mm_gu | 10,171,865 | pipelined | 2,088,824 | 7.1% | 34.5% |
| mm_o | 3,995,302 | pipelined | 764,714 | 6.6% | 34.3% |
| mm_qkv | 4,616,358 | pipelined | 966,481 | 7.1% | 33.9% |
| mm_lm | 38,627,645 | pipelined | 11,171,981 | 0.7% | 2.3% |
| gemm_512_512_512_B | 3,511,054 | pipelined | 556,612 | 14.9% | 94.2% |
| gemm_12544_256_64_B | 5,867,168 | pipelined | 836,773 | 13.7% | 95.9% |
| gemm_12544_64_256_B | 6,427,713 | pipelined | 853,660 | 12.5% | 94.0% |
| gemm_3136_512_128_B | 5,464,021 | pipelined | 835,642 | 14.7% | 96.1% |
| gemm_3136_128_512_B | 5,713,525 | pipelined | 849,094 | 14.1% | 94.5% |
| gemm_784_256_1024_B | 5,623,236 | pipelined | 834,786 | 14.3% | 96.2% |
| mm_down_B | 11,061,572 | pipelined | 2,007,894 | 6.5% | 35.9% |
| mm_gu_B | 10,202,325 | pipelined | 2,043,516 | 7.1% | 35.3% |
| mm_o_B | 4,021,019 | pipelined | 747,938 | 6.5% | 35.0% |
| fc7_49_512_2048_B | 2,618,991 | reuse256 | 290,318 | 7.7% | 69.1% |
| sq7_49_2048_512_B | 2,682,439 | reuse256 | 289,659 | 7.5% | 69.3% |
| odd_196_256_1000_B | 1,427,456 | pipelined | 235,638 | 13.7% | 83.2% |
| nconv_56_64_B | 9,342,540 | default (dry3) | 561,409 | 4.8% | 80.4% |
| nconv_56_64_relu_B | 9,343,179 | default (dry3) | 561,444 | 4.8% | 80.4% |
| nconv_28_128_relu_B | 14,149,474 | default (dry3) | 523,823 | 3.2% | 86.2% |
| nconv_14_256_relu_B | 26,164,811 | default (dry3) | 509,059 | 1.7% | 88.7% |
| nconv_56_128_s2_relu_B | 9,459,466 | default (dry3) | 604,561 | 4.8% | 74.7% |

Merlin's kernels here come from its kernel generator with its own schedules. They are not the code in Merlin's ResNet, which reaches 42.5% use on the whole model. Do not read this table as Merlin's best possible result.

On the two attention kernels, IREE is 9% faster on `att_pv_perhead` and 34% slower on `att_qk_perhead`. Its Gemmini dispatch alone is faster on both, 7,936 cycles against Merlin's 18,013 and 12,156 against 31,728. The rest is the fixed cost of calling an IREE function. With IREE's default runtime the calls take 53,442 (`qk`) and 57,274 (`pv`). Whole models can only use the default runtime.

## Ops

[OPS.md](OPS.md) counts coverage for both compilers on two sets of programs.
