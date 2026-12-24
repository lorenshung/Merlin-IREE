# Gemmini plugin fixes for the IREE baseline

October's IREE numbers included slowdowns caused by the Gemmini plugin, its flags and a few IREE defaults that do not suit a scalar core. This change removes the ones found so far.

## Results

On AWS F2 at October's bitstream, the only like-for-like comparison:

| Model | October | Fixed | Gain |
|---|---|---|---|
| ResNet-50 INT8 | 2,088,696,169 | 323,289,748 | 6.5x |
| TinyLlama-1.1B INT8, 16 tokens | 13,360,733,021 | 4,051,950,918 | 3.3x |
| SmolVLA INT8, 1 denoise step | 1,228,473,542,136 | 255,979,097,711 | 4.8x |

- [F2.md](F2.md) has the 16 canonical kernels, output checks and the effect of each change.
- [KERNELS.md](KERNELS.md) has 40 kernels on the local U250, measured before the latest speedups.
- [OPS.md](OPS.md) has core ATen op coverage.

The ResNet model was rebuilt from the surviving ONNX file with a synthetic input, because the original MLIR was not found.

## Building the compiler

The plugin source in `compiler/` is complete. IREE itself also needs two patches, because `third_party/iree_bar` is a submodule. From the repository root, with the submodule checked out at `0f39f82b8`:

1. `git apply --include='third_party/*' work-2026-10/fixW/merged-compiler-fixes.patch`
2. `git apply work-2026-12/gemmini-fixes/patches/iree-core.patch`

A fresh clone of the first pull request, with both patches, built in 15 minutes. It generated the same assembly as the tested compiler for all three models and the kernels.

## Plugin changes

- Tile selection. Matmul output tiles were capped at 16x16. A matmul now runs as one workgroup unless it needs a stack temporary.
- Native convolution. Stride-1 and ReLU convolutions now match, addresses include the buffer offset, and output rows can have a pitch. 1x1 convolutions become matmuls.
- Other convolutions. A convolution that Gemmini's convolution loop cannot run becomes a matmul over gathered windows. That covers an i32 result, a zero point, uneven strides, dilation and a sliced input. `ConvLoop.cpp` holds the rules.
- A convolution without a bias, or with a requantization that multiplies by one scale and never divides, now runs in Gemmini's convolution loop.
- ReLU after an int8 convolution. Gemmini's convolution loop now runs every common way to write it: `maxsi`, any `cmpi` or `cmpf` with `select`, a clip that starts at 0, a max before requantization, and an fp32 ReLU between two quantizations. Only `x > 0 ? x : 0` matched before.
- Steps after the convolution. ReLU6, leaky ReLU, a shortcut addition and a rescale now run as their own dispatch, so the convolution keeps the fast loop.
- Two kinds of int8 convolution gave wrong results and now give correct ones: a bias that varies per pixel, and a kernel that is not square. October's plugin has the same code. None of the three models or the kernels uses either.
- Fp32 convolutions also become a matmul over gathered windows, which stay on Rocket. This is SmolVLA's patch embedding.
- Batch matmul. An int8 `linalg.batch_matmul` splits into one matmul per batch.
- Int8 sums. Elementwise add, subtract, negate, scale and ReLU run through the accumulator. Sums and average pools become a matmul with a constant count matrix.
- Requantization. f64 scale constants fold to f32, a fused bias add is split back out, and epilogues write in place.
- A zero fill is no longer loaded as a bias, and no longer written before Gemmini overwrites the output.
- ResNet's shortcut additions look up a table of all 65,536 int8 results. The compiler fills it with the same f32 operations, so the output does not change.
- Convolution windows and zero padding are copied as 8-byte words.
- Constant fp32 weights at least 256 columns wide are stored by output column.
- Padded i8 maxpool stays in i8.

## IREE changes

These change IREE itself, so describe the baseline as IREE with these fixes.

- `math.roundeven` is left to LLVM on RISC-V with `+f`, which emits one `fcvt` with round-to-nearest-even.
- The bare-metal ELF loader places dispatch code at a 4096-byte aligned address. Plain `malloc` misaligned constants.
- CPU attention no longer tiles a small static value dimension. Tiling it recomputed the scores and softmax for every tile.
- An operation whose result every step of a loop reads in full is no longer recomputed inside that loop. SmolVLA's softmax recomputed a row's maximum for every two elements it summed.
- Fp32 matmuls without vector registers use a 4x4 tile, or 1x16 for one row. IREE's 8x32 default does not fit in 32 registers.
- The runtime no longer clears HAL buffers when it allocates them. Their contents were never guaranteed.

## Flags that differ from October

- `--iree-gemmini-bank-rows=4096 --iree-gemmini-acc-rows=1024`. October used half of each.
- `--iree-llvmcpu-use-fast-min-max-ops`, which differs only for NaN.
- `iree-preprocessing-convert-1x1-filter-conv2d-to-matmul` replaces `iree-global-opt-convert-conv2d-to-img2col`.
- Three IREE passes now run in the preprocessing pipeline to split attention early: `iree-linalg-ext-convert-attention-to-online-attention`, `iree-linalg-ext-decompose-attention` and `iree-linalg-ext-decompose-aggregated-ops`.
- SmolVLA drops `--iree-input-demote-f64-to-f32=false`. Keeping f64 math leaves `sin`, `cos` and `exp` undefined at link time.
- TinyLlama adds `--iree-opt-const-eval=false` and leaves out `--torch-pytorch-cpu-numerics`.

## Checks

- 24 of 24 canonical kernels match NumPy bit for bit on F2.
- 40 of 40 matmul, convolution and attention kernels match on Spike with the latest build, and on the U250 with the build before it.
- 32 of 32 elementwise, sum and pool kernels match on F2 with the latest build.
- ResNet and TinyLlama outputs are bit-identical before and after the latest speedups.
- 8 convolution endings, 7 convolution shapes, 12 ReLU spellings and 7 plain variants match NumPy bit for bit on the U250. The endings and shapes ran there before the ReLU changes. All four sets match on Spike with the latest build. They are in `scripts/models/` under `tails`, `shapes`, `relu` and `plain`.
- The convolution and cleanup changes leave the generated assembly the same for all three models and for every kernel except `nconv_28_128_nobias_B`, which now uses the convolution loop.
- 26 of 27 plugin lit tests pass. `translate-to-llvmir` needs `mlir-translate`, which is not installed, and fails the same way on October's build.
- TinyLlama and SmolVLA miss the 0.001 tolerance against PyTorch, and so does IREE on x86 without Gemmini. [F2.md](F2.md) has the details.

## Not done

- One of SmolVLA's two attention matmuls costs 2.9 cycles per multiply, against 2.0 for the other, because it reads its second matrix by column.
- There is no Merlin comparison here. U250 and F2 cycles differ, so compare both compilers on one FPGA.
- `--iree-gemmini-round-residual-operands` stays off. It moves some shortcut additions to Gemmini, but it rounds twice and changes the output.

`scripts/` holds the scripts as run. They contain absolute paths from the machine they ran on.
