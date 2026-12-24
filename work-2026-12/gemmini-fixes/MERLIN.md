# IREE, Merlin and Gemmini's C library on one FPGA

All numbers here are Rocket cycles on the local U250 with the FPGA image that IREE's runs use, `FireSimGemminiRocketConfig`. They do not compare with F2 cycles.

## ResNet-50 INT8

| | Rounding of shortcut inputs | Cycles | Without input conversion | Use of Gemmini |
|---|---|---|---|---|
| Gemmini's C library | Each input | 30,212,826 | 30,212,826 | 52.9% |
| Merlin | Each input | 37,539,161 | 37,539,161 | 42.5% |
| IREE, `--iree-gemmini-round-residual-operands` | Each input | 51,875,285 | 40,073,773 | 30.8% |
| IREE, default flags | Exact | 143,014,059 | 131,215,946 | 11.2% |
| IREE before this change | Exact | 321,242,571 | not measured | 5.0% |
| IREE, October | Exact | 2,172,224,897 | not measured | 0.7% |

"Use" is 4.089G int8 multiplies divided by the cycles in the first column and by 256.

- **Rounding.** Gemmini's adder rounds each input of a shortcut addition. Merlin and the C library use it. IREE is exact by default, so Rocket adds. Compare IREE to Merlin with the flag on, and report both rows.
- **Input conversion.** IREE's model takes a 3x224x224 fp32 image. Rocket quantizes and transposes it in 11.8M cycles. The first step timed for Merlin and the library is the first convolution, which takes 2.0M cycles, so their input must already be converted. The fourth column leaves that step out.
- **C library.** Its last layer returned zeros in 0.4M cycles. Merlin's took 3.6M, so expect about 33M for a correct run.
- **Merlin uses the library.** 25 of Merlin's 71 steps call Gemmini's C library.
- **Weights.** All 54 of IREE's weight tensors appear in both of the other binaries. The input image differs.
- **Output.** Both IREE rows are inside the 0.6 tolerance on every logit, with largest errors of 0.21 (exact) and 0.33 (rounded). The reference top class is 701 and IREE's is 892 in both rows, as before this change. The input is synthetic, so the top class says little.
- **Repeat runs.** Three calls of the rounded build are within 0.1% of each other.

With the flag, all 16 shortcut additions run on Gemmini and differ from exact rounding by at most 2. The compiler checks all 65,536 input pairs of each addition and keeps any that differ by more on Rocket. Merlin's 16 additions also differ by at most 2.

### Where IREE's 51.9M cycles go

| Step | Cycles |
|---|---|
| Input quantize and transpose, Rocket | 11.8M |
| Convolutions | 11.6M |
| Matmuls | 11.2M |
| Copies for padding, Rocket | 5.8M |
| Runtime between steps | 4.4M |
| One bias broadcast, Rocket | 2.9M |
| Shortcut additions | 2.7M |
| Average pool | 0.8M |
| Max pool | 0.6M |

## Kernels

Merlin's column is the best of the schedules I tried for that kernel. IREE's column is the final build.

| kernel | Merlin | schedule | IREE now | Merlin use | IREE use |
|---|---|---|---|---|---|
| gemm_512_512_512 | 3,705,182 | pipelined | 633,830 | 14.2% | 82.7% |
| gemm_12544_256_64 | 6,064,875 | pipelined | 957,752 | 13.2% | 83.8% |
| gemm_12544_64_256 | 7,153,233 | pipelined | 2,128,130 | 11.2% | 37.7% |
| gemm_3136_512_128 | 5,569,391 | pipelined | 925,930 | 14.4% | 86.7% |
| gemm_3136_128_512 | 6,151,552 | pipelined | 1,241,148 | 13.1% | 64.7% |
| gemm_784_256_1024 | 6,001,329 | pipelined | 922,923 | 13.4% | 87.0% |
| conv_56_64 | 38,635,157 | default (dry3) | 20,696,290 | 4.7% | 8.7% |
| conv_28_128 | 57,713,196 | default (dry3) | 10,761,852 | 3.1% | 16.8% |
| conv_14_256 | 104,630,769 | default (dry3) | 6,642,657 | 1.7% | 27.2% |
| att_pv_perhead | 31,728 | default (dry3) | 138,186 | 6.5% | 1.5% |
| att_qk_perhead | 18,013 | pipelined | 137,019 | 11.4% | 1.5% |
| mm_down | 11,045,124 | pipelined | 3,567,025 | 6.5% | 20.2% |
| mm_gu | 10,171,865 | pipelined | 2,890,625 | 7.1% | 24.9% |
| mm_o | 3,995,302 | pipelined | 1,105,754 | 6.6% | 23.7% |
| mm_qkv | 4,616,358 | pipelined | 1,345,433 | 7.1% | 24.4% |
| mm_lm | 38,627,645 | pipelined | 14,040,229 | 0.7% | 1.8% |
| gemm_512_512_512_B | 3,511,054 | pipelined | 614,969 | 14.9% | 85.3% |
| gemm_12544_256_64_B | 5,867,168 | pipelined | 886,543 | 13.7% | 90.6% |
| gemm_12544_64_256_B | 6,427,713 | pipelined | 1,220,651 | 12.5% | 65.8% |
| gemm_3136_512_128_B | 5,464,021 | pipelined | 905,453 | 14.7% | 88.7% |
| gemm_3136_128_512_B | 5,713,525 | pipelined | 935,018 | 14.1% | 85.9% |
| gemm_784_256_1024_B | 5,623,236 | pipelined | 891,392 | 14.3% | 90.1% |
| mm_down_B | 11,061,572 | pipelined | 3,556,756 | 6.5% | 20.3% |
| mm_gu_B | 10,202,325 | pipelined | 2,864,167 | 7.1% | 25.2% |
| mm_o_B | 4,021,019 | pipelined | 1,099,593 | 6.5% | 23.8% |
| fc7_49_512_2048_B | 2,618,991 | reuse256 | 339,143 | 7.7% | 59.2% |
| sq7_49_2048_512_B | 2,682,439 | reuse256 | 413,128 | 7.5% | 48.6% |
| odd_196_256_1000_B | 1,427,456 | pipelined | 275,794 | 13.7% | 71.1% |
| nconv_56_64_B | 9,342,540 | default (dry3) | 1,153,277 | 4.8% | 39.2% |
| nconv_56_64_relu_B | 9,343,179 | default (dry3) | 1,139,178 | 4.8% | 39.6% |
| nconv_28_128_relu_B | 14,149,474 | default (dry3) | 857,044 | 3.2% | 52.7% |
| nconv_14_256_relu_B | 26,164,811 | default (dry3) | 840,341 | 1.7% | 53.7% |
| nconv_56_128_s2_relu_B | 9,459,466 | default (dry3) | 2,069,453 | 4.8% | 21.8% |

Merlin's kernels here come from its kernel generator with its own schedules. They are not the code in Merlin's ResNet, which reaches 42.5% use on the whole model. Do not read this table as Merlin's best possible result.

IREE is slower on the two attention kernels, because its fixed cost per head is higher.

## Ops

[OPS.md](OPS.md) counts coverage for both compilers on two sets of programs.
