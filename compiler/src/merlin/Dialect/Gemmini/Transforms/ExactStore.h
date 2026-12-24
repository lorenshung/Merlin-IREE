#ifndef MERLIN_DIALECT_GEMMINI_TRANSFORMS_EXACTSTORE_H_
#define MERLIN_DIALECT_GEMMINI_TRANSFORMS_EXACTSTORE_H_

#include <cstdint>
#include <optional>

#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::Gemmini {

// A model computes round(f32(acc) * scaleIn / scaleOut), which rounds three
// times. Gemmini's store has one scale, computes round(f32(acc) * scale), and
// cannot add a zero point after it rounds. These functions compare the two at
// every accumulator value where the result changes.

/// The scale of a store that gives clip(round(acc * scaleIn / scaleOut)) for
/// every accumulator value, with the clip to [-128, 127]. Often there is none
/// when scaleIn / scaleOut is below 0.001.
std::optional<float> fitStoreScale(float scaleIn, float scaleOut);

/// One Gemmini store of clip(round((acc + biasShift) * scale), -128, 127).
/// Subtracting `shift` gives the model's rounded value, once both are clamped to
/// the part of the range that this store serves. That part starts where the store
/// before it ends.
struct ShiftedStore {
	float scale;
	int64_t shift;
	int32_t biasShift;
	int64_t end;
};

/// Finds the stores that together give round(acc * scaleIn / scaleOut) clamped to
/// [first, last], in ascending order. Fails if that takes more than `maxStores`.
/// Two stores with the same bias shift have the same scale. IREE would otherwise
/// merge their matmuls or convolutions into one that feeds two different stores,
/// which Gemmini cannot run.
std::optional<llvm::SmallVector<ShiftedStore>> coverWithShiftedStores(
	float scaleIn, float scaleOut, int64_t first, int64_t last,
	int64_t maxStores);

} // namespace mlir::iree_compiler::Gemmini

#endif // MERLIN_DIALECT_GEMMINI_TRANSFORMS_EXACTSTORE_H_
