# Gemmini plugin fixes for the IREE baseline

October's IREE numbers included slowdowns caused by the Gemmini plugin and its flags, not by IREE. These patches remove the ones found so far. ResNet-50 INT8 runs 5.1x faster at the same precision flags, with bit-identical output.

## Results

Rocket cycles on the local U250 (DIM16, `alveo_u250_firesim_gemmini_rocket_30mhz`).

| Workload | October | Fixed | Gain |
|---|---|---|---|
| ResNet-50, precision flags on | 3,963,501,727 | 778,376,609 | 5.09x |
| ResNet-50, October without the flags, fixed with them | 2,172,224,897 | 778,376,609 | 2.79x |
| SmolVLA-shaped attention, 4 queries, stock IREE path | 792,916,757 | 79,569,262 | 9.97x |

Per-kernel numbers are in [KERNELS.md](KERNELS.md).

ResNet is one cold run per build. Attention and kernels are one warm run. The ResNet model was rebuilt from the surviving ONNX file with a synthetic input, because the original MLIR was not found. The October rebuild is within 4% of the published F2 cycles.

## Applying the patches

The patches do not apply to this branch's `compiler/`, which is unmodified upstream. They apply to the 26 October snapshot (`iree-latest-compiler-and-examples.zip`, SHA-256 `5533b1628c611063ecad133c879aaecd20de25acb8276e4b56a8b66285a65231`), which holds local edits that are not published here. From the snapshot's `source/Merlin-IREE`, in order:

1. `work-2026-10/fixW/merged-compiler-fixes.patch`
2. `patches/01-gemmini-plugin.patch`
3. `patches/02-iree-core.patch`

This sequence was checked to reproduce the tested sources.

## Plugin changes (01)

- Tile selection. Matmul output tiles were capped at 16x16. A matmul now runs as one workgroup unless it needs a stack temporary.
- Native convolution. Stride-1 and ReLU convolutions now match, addresses include the buffer offset, and output rows can have a pitch. 1x1 convolutions become matmuls.
- Requantization. f64 scale constants fold to f32, a fused bias add is split back out, and epilogues write in place.
- A zero fill is no longer loaded as a bias.
- Padded i8 maxpool stays in i8.

## IREE changes (02)

These change IREE itself, so describe the baseline as IREE with these fixes.

- `math.roundeven` is left to LLVM on RISC-V with `+f`, which emits one `fcvt` with round-to-nearest-even.
- CPU attention no longer tiles a small static value dimension. Tiling it recomputed the scores and softmax for every tile.

## Flags that differ from October

- `--iree-gemmini-bank-rows=4096 --iree-gemmini-acc-rows=1024`. October used half of each.
- `--iree-llvmcpu-use-fast-min-max-ops`, which differs only for NaN.
- `iree-preprocessing-convert-1x1-filter-conv2d-to-matmul` replaces `iree-global-opt-convert-conv2d-to-img2col`.

## Checks

- 39 of 39 kernels match the NumPy reference on the U250. The October build passes all 34 it was given.
- The three ResNet builds give the same output hash on the U250.
- 19 of 20 plugin lit tests pass. `translate-to-llvmir` needs `mlir-translate`, which is not installed, and fails the same way on October's build.
- The ResNet and kernel runs used the build just before a final cleanup of the maxpool pattern. The final build gives the same ResNet output and instruction count on Spike.

## Not done

- SmolVLA and TinyLlama have no new full-model numbers. October's SmolVLA build used a different attention path, so the attention gain may not carry over.
- ResNet residual adds still run on Rocket, at an estimated 75% of the remaining cycles.
- Some raw i32 kernels are still slower than Merlin's F2 numbers. U250 and F2 cycles differ by up to 39% on some kernels, so compare both on one FPGA.

`scripts/` holds the scripts as run. They contain absolute paths from the machine they ran on.
