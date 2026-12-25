# Core ATen op coverage, IREE and Merlin

Merlin places 57 of the 193 core ATen overloads on Gemmini. How many of those 57 IREE places depends on who writes the test program.

| Of Merlin's 57 overloads, placed on Gemmini | IREE, October | IREE before this change | IREE now | Merlin |
|---|---|---|---|---|
| Programs written for IREE | 4 | 30 | 30 | not run |
| Merlin's own test programs | 2 | 3 | 20 | 57 |

An overload counts if its code has at least one Gemmini instruction. Quote both rows. Across all 193 overloads, 186 compile for some device.

Of Merlin's 57 programs, 54 compile and all 54 return the exact reference on Spike. `col2im`, `convolution_backward` and `flip` stop IREE with an assertion, "nonpositive multiplying coefficient", and did in October too.

Merlin's programs are small and already partly lowered. Its `convolution` arrives as gathered windows and a matmul with widened inputs. IREE fuses the windows into the matmul, which then runs on Rocket. IREE does run ordinary convolutions on Gemmini, as in ResNet.

## What IREE places on Gemmini, in programs written for it

- **Matrix ops:** `mm`, `addmm`, `bmm`, `convolution`, `convolution_backward`
- **Elementwise ops:** `add`, `sub`, `neg`, `relu`, `mul.Scalar`, `div.Scalar`, with the `Scalar` forms of `add` and `sub`
- **Sums, means and average pools:** `sum`, `mean`, `avg_pool1d` to `avg_pool3d`, the three adaptive average pools, `col2im`
- **Shape and copy ops:** `alias`, `clone`, `copy`, `_to_copy`, `squeeze`, `unsqueeze`

The other 27 of Merlin's 57 run on Rocket under IREE. Most of them move data or fill it, such as `permute`, `cat` and `full`.

## Cycles for the new ops

Warm Rocket cycles on the local U250, median of two warm calls. All 32 kernels match NumPy bit for bit. `sm_` is 16x16, `odd_` has a size that is not a multiple of 16, and `lg_` is a large case. "Before" is this branch's compiler without int8 sums.

```
kernel                          Before         Fixed    Gain
sm_add                          48,645        45,852    1.06x
sm_sub                          46,623        43,689    1.07x
sm_neg                          39,588        37,354    1.06x
sm_relu                         38,918        37,123    1.05x
sm_half                         39,388        37,220    1.06x
sm_addc_i32                     38,374        38,441    1.00x
sm_mulc_i32                     38,154        38,308    1.00x
sm_neg_i32                      38,547        38,346    1.01x
sm_sub_i32                      44,481        43,967    1.01x
sm_widen_i32                    38,165        37,876    1.01x
odd_add                         49,003        43,155    1.14x
odd_sub                         49,081        43,294    1.13x
odd_addc_i32                    40,727        38,177    1.07x
lg_add                      14,561,092     1,393,334   10.45x
lg_sub                      14,906,585     1,610,072    9.26x
lg_neg                      11,037,285     1,228,650    8.98x
lg_relu                      8,558,401     1,208,136    7.08x
lg_half                     11,366,406     1,227,593    9.26x
lg_addc_i32                 12,920,259     4,654,195    2.78x
lg_mulc_i32                 12,919,182     4,681,277    2.76x
lg_neg_i32                  12,920,372     4,744,917    2.72x
lg_sub_i32                  14,885,125     4,902,970    3.04x
lg_widen_i32                12,117,637     4,588,559    2.64x
sm_sum0                         42,211        40,886    1.03x
sm_sum1                         39,040        38,064    1.03x
sm_sumall                       37,999        38,022    1.00x
lg_sum0                      5,967,171       242,119   24.65x
lg_sum1                      2,446,690       181,956   13.45x
lg_sumall                    2,424,434     1,707,610    1.42x
lg_gap_7x7x2048                480,562        68,501    7.02x
sm_avgpool2x2                   71,264        67,216    1.06x
lg_avgpool2x2                  832,942       668,573    1.25x
```

Small ops gain little, because the fixed cost of a dispatch dominates them.

## Load order

Gemmini waits for an earlier load to issue, not to finish. A load that overwrites accumulator rows can therefore land after a later load that adds to the same rows. The first version of the int8 sum lowering had this bug. Three large kernels gave wrong output on the U250, and all 32 passed on Spike, which runs one command at a time.

The lowering now issues a fence between the overwriting loads and the accumulating loads. Check any new accumulator pattern on the FPGA, not only on Spike.

## How it was measured

- **Gemmini placement.** `scripts/ops/gen57.py` writes one int8 `linalg` program for each of Merlin's 57 overloads. `scripts/ops/run.sh` compiles it and counts Gemmini instructions in the assembly. An op counts if there is at least one. `scripts/ops/own57.py` converts Merlin's own 57 programs, and `scripts/ops/count.sh` counts them the same way. One of them, `copy`, has IR that MLIR rejects. The script adds the missing widening.
- **Correct results.** The kernels above cover the elementwise ops, `sum` and 2D average pooling. Means, 1D and 3D pools, adaptive pools and `col2im` are confirmed only to compile to Gemmini code.
- **Compile count.** The 193 fp32 captures from Merlin's op suite, compiled for RV64GC with the plugin enabled. None of them uses Gemmini, because they are fp32.
- **Host results.** 174 of the 193 captures match the PyTorch values on an x86 host. The other 19 include compile failures, ops with undefined output such as `empty`, and cases the test script does not handle.
