# Gemmini plugin fixes for the IREE baseline

October's IREE numbers included slowdowns caused by the Gemmini plugin and its flags, not by IREE. This change removes the ones found so far. ResNet-50 INT8 runs 5.1x faster at the same precision flags, with bit-identical output.

## Results

Rocket cycles on the local U250 (DIM16, `alveo_u250_firesim_gemmini_rocket_30mhz`).

| Workload | October | Fixed | Gain |
|---|---|---|---|
| ResNet-50, precision flags on | 3,963,501,727 | 778,376,609 | 5.09x |
| ResNet-50, October without the flags, fixed with them | 2,172,224,897 | 778,376,609 | 2.79x |
| SmolVLA-shaped attention, 4 queries, stock IREE path | 792,916,757 | 79,569,262 | 9.97x |
| TinyLlama INT8, October on F2, fixed on the U250 | 13,362,634,591 | 12,702,703,412 | 1.05x |

TinyLlama is not a controlled comparison. October ran on a different FPGA and used `--torch-pytorch-cpu-numerics`, which this build leaves out. In October's run, the fp32 output layer took 82% of the cycles. It runs on Rocket, so Gemmini fixes cannot speed it up.

Per-kernel numbers are in [KERNELS.md](KERNELS.md). Op coverage is in [OPS.md](OPS.md).

ResNet and TinyLlama are one cold run per build. Attention and kernels are one warm run. The ResNet model was rebuilt from the surviving ONNX file with a synthetic input, because the original MLIR was not found. The October rebuild is within 4% of the published F2 cycles.

## Building the compiler

The plugin source in `compiler/` is complete. IREE itself also needs two patches, because `third_party/iree_bar` is a submodule. From the repository root, with the submodule checked out at `0f39f82b8`:

1. `git apply --include='third_party/*' work-2026-10/fixW/merged-compiler-fixes.patch`
2. `git apply work-2026-12/gemmini-fixes/patches/iree-core.patch`

The resulting source files match the tested ones. A build from a fresh clone has not been tried.

## Plugin changes

- Tile selection. Matmul output tiles were capped at 16x16. A matmul now runs as one workgroup unless it needs a stack temporary.
- Native convolution. Stride-1 and ReLU convolutions now match, addresses include the buffer offset, and output rows can have a pitch. 1x1 convolutions become matmuls.
- Other convolutions. A convolution with no bias, or with an i32 result, becomes a matmul over gathered windows.
- Batch matmul. An int8 `linalg.batch_matmul` splits into one matmul per batch.
- Int8 sums. Elementwise add, subtract, negate, scale and ReLU run through the accumulator. Sums and average pools become a matmul with a constant count matrix.
- Requantization. f64 scale constants fold to f32, a fused bias add is split back out, and epilogues write in place.
- A zero fill is no longer loaded as a bias.
- Padded i8 maxpool stays in i8.

## IREE changes

These change IREE itself, so describe the baseline as IREE with these fixes.

- `math.roundeven` is left to LLVM on RISC-V with `+f`, which emits one `fcvt` with round-to-nearest-even.
- The bare-metal ELF loader places dispatch code at a 4096-byte aligned address. Plain `malloc` misaligned constants.
- CPU attention no longer tiles a small static value dimension. Tiling it recomputed the scores and softmax for every tile.

## Flags that differ from October

- `--iree-gemmini-bank-rows=4096 --iree-gemmini-acc-rows=1024`. October used half of each.
- `--iree-llvmcpu-use-fast-min-max-ops`, which differs only for NaN.
- `iree-preprocessing-convert-1x1-filter-conv2d-to-matmul` replaces `iree-global-opt-convert-conv2d-to-img2col`.

## Checks

- 40 of 40 matmul, convolution and attention kernels match NumPy on the U250. The October build passes all 34 it was given.
- 32 of 32 elementwise, sum and pool kernels match NumPy on the U250.
- The three ResNet builds give the same output hash on the U250.
- The final compiler generates the same assembly as the measured builds for the 40 kernels, ResNet and TinyLlama.
- 22 of 23 plugin lit tests pass. `translate-to-llvmir` needs `mlir-translate`, which is not installed, and fails the same way on October's build.
- TinyLlama gives the same output on the U250 and Spike. It misses the 0.001 tolerance against PyTorch on 467,712 of 512,000 logits, with a largest error of 1.73. Stock IREE on x86 misses on the same number. October's flag avoids this.

## Not done

- SmolVLA compiles, but it has no new cycle count.
- ResNet residual adds still run on Rocket, at an estimated 75% of the remaining cycles. `--iree-gemmini-round-residual-operands` moves 11 of the 16 to Gemmini, but it rounds twice and changes the output. It is off by default.
- There is no Merlin comparison here. U250 and F2 cycles differ by up to 39% on some kernels, so compare both compilers on one FPGA.

`scripts/` holds the scripts as run. They contain absolute paths from the machine they ran on.
