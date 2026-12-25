#ifndef MERLIN_DIALECT_GEMMINI_TRANSFORMS_CONVLOOP_H_
#define MERLIN_DIALECT_GEMMINI_TRANSFORMS_CONVLOOP_H_

#include <optional>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"

namespace mlir::iree_compiler::Gemmini {

// What Gemmini's convolution loop (loop_conv_ws) can run. Preprocessing asks
// before it keeps a convolution whole, and lowering asks before it emits one.

/// The stride of a 6-loop HWC convolution that the loop can run: a square kernel,
/// one stride for both directions and no dilation.
std::optional<int64_t> getConvLoopStride(linalg::GenericOp conv);

/// An i8 x i8 -> i32 convolution over (h, w, f, y, x, c), or (n, h, w, f, y, x, c)
/// for a batch. The windows of one output row are the rows of a matrix that
/// starts at the row's first pixel and steps by strideW pixels, so Gemmini's
/// matmul loop can read them from the image.
struct WindowedMatmul {
	int64_t strideH, strideW, dilationH;
};
std::optional<WindowedMatmul> matchWindowedMatmul(linalg::GenericOp op);

bool isZeroFilled(Value tensor);

/// Whether the body of `op` is out + sext(lhs) * sext(rhs).
bool isMulAccBody(linalg::GenericOp op);

/// Whether `map` reads one bias per output channel, the only kind the loop adds.
bool isPerChannelBias(AffineMap map);

/// Whether the elements of `type` are contiguous in memory.
bool isPacked(MemRefType type);

/// The distance between the rows of a 1xHxWxC or HxWxC output, in pixels. Fails
/// when the rows themselves are not contiguous.
FailureOr<int64_t> getOutputRowPitchInPixels(MemRefType type);

/// The scalar ops of an i32 -> i8 requantization:
///   i8(min(max(round(f32(x) * scaleIn / scaleOut) + zeroPoint, low), high)).
/// scaleOut is 1 when there is no division.
struct Int8Requant {
	SmallVector<Operation *, 8> ops;
	arith::MulFOp mul;
	arith::DivFOp div; // null when there is no division
	arith::AddFOp add;
	arith::MaximumFOp max;
	arith::MinimumFOp min;
	double scaleIn, scaleOut, zeroPoint, low, high;
	float storeScale = 0; // only set by matchInt8Requant
	Value getResult() const { return ops.back()->getResult(0); }
};

/// Matches the requantization of `value`. Every step must be the only use of the
/// one before. A step may sit in the next elementwise linalg.generic when that
/// generic is the only consumer of the previous one.
std::optional<Int8Requant> matchAnyInt8Requant(Value value);

/// Matches only what one Gemmini store computes exactly, and sets `storeScale`.
/// It has no zero point and clips to the whole i8 range.
std::optional<Int8Requant> matchInt8Requant(Value value);

/// The store that ends a Gemmini convolution loop.
struct ConvStore {
	float scale;
	bool relu;
	Value stored;
};

/// Matches a requantization of `biased`, optionally followed by a ReLU.
std::optional<ConvStore> matchConvStore(Value biased);

/// Whether nothing reads `stored` that IREE would fuse into the same dispatch.
bool endsConvDispatch(Value stored);

/// Splits the elementwise generic around `scalar` so that a tensor holds it, and
/// returns that tensor. Fails if the generic cannot be split.
FailureOr<Value> splitAfter(Value scalar, RewriterBase &rewriter);

/// Rewrites every spelling of an int8 ReLU, before or after requantization, into
/// the select that matchReluSource accepts.
void populateReluNormalizationPatterns(RewritePatternSet &patterns);

/// The scalar that `tensor` becomes in the elementwise linalg.generic that is its
/// only consumer, looking through reshapes. Null if there is none.
Value getElementwiseUse(Value tensor);

/// The i8 value that `quant` requantizes with no scale, which returns it
/// unchanged. Null if it does anything else.
Value getIdentityRequantSource(arith::FPToSIOp quant);

/// Returns x when `value` is x > 0 ? x : 0, and null otherwise.
Value matchReluSource(Value value);

} // namespace mlir::iree_compiler::Gemmini

#endif // MERLIN_DIALECT_GEMMINI_TRANSFORMS_CONVLOOP_H_
