#ifndef MERLIN_DIALECT_GEMMINI_TRANSFORMS_ZEROPOINT_H_
#define MERLIN_DIALECT_GEMMINI_TRANSFORMS_ZEROPOINT_H_

#include <cstdint>
#include <optional>

#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::Gemmini {

/// One Gemmini store of clip(round((acc + biasShift) * scale), -128, 127). It
/// holds clip(rounded + shift, -128, 127) for the values of `rounded` it serves.
struct ShiftedStore {
	float scale;
	int64_t shift;
	int32_t biasShift;
	/// This store is exact below `end`. From `end` up, read the next store.
	int64_t end;
};

/// Finds at most `maxStores` stores that together give rounded = round(acc * scaleIn / scaleOut)
/// exactly over [first, last], in ascending order. Gemmini cannot add a zero
/// point after it rounds, and an integer bias shift rarely rounds the same way
/// over the whole range, so this compares every rounding boundary.
std::optional<llvm::SmallVector<ShiftedStore>> coverWithShiftedStores(
	float scaleIn, float scaleOut, int64_t first, int64_t last,
	int64_t maxStores);

} // namespace mlir::iree_compiler::Gemmini

#endif // MERLIN_DIALECT_GEMMINI_TRANSFORMS_ZEROPOINT_H_
