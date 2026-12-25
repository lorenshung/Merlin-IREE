#ifndef MERLIN_DIALECT_GEMMINI_TRANSFORMS_INT8TABLE_H_
#define MERLIN_DIALECT_GEMMINI_TRANSFORMS_INT8TABLE_H_

#include "llvm/ADT/SetVector.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"

namespace mlir::iree_compiler::Gemmini {

/// A scalar computed from i8 values and constants only.
struct Int8Function {
	Value result;
	llvm::SmallSetVector<Value, 2> inputs;
	/// Every op between the inputs and the result, except constants.
	llvm::SmallSetVector<Operation *, 8> ops;

	/// Evaluates the function for every combination of inputs. The last input is
	/// the low byte of the index. Fails on an op it cannot reproduce exactly.
	FailureOr<SmallVector<int8_t>> tabulate() const;
};

/// Finds the i8 values that `result` is computed from. With `throughProducers`
/// it also looks into the elementwise generics that only feed this one.
std::optional<Int8Function> matchInt8Function(
	Value result, bool throughProducers);

/// A constant tensor of 256 entries, and the entry for the i8 scalar `x`.
Value createInt8Table(OpBuilder &b, Location loc, ArrayRef<int8_t> entries);
Value lookUpInt8(OpBuilder &b, Location loc, Value table, Value x);

/// One pass through Gemmini's accumulator. It loads x as
/// v = clip(round(x * loadScale)) and stores clip(round(v * storeScale)), then
/// applies the ReLU. Both clips are to [-128, 127].
struct ScaledCopy {
	float loadScale, storeScale;
	bool relu;
};

/// Whether `copy` gives `table[uint8(x)]` for all 256 values of x.
bool computes(const ScaledCopy &copy, ArrayRef<int8_t> table);

/// Finds a pass that gives `table[uint8(x)]` for all 256 values of x.
std::optional<ScaledCopy> fitScaledCopy(ArrayRef<int8_t> table);

/// clip((first[uint8(x)] + second[uint8(y)]) >> shift, low, high), which Rocket
/// computes without a float.
struct ShiftedSum {
	SmallVector<int32_t> first, second;
	int64_t shift, low, high;
};

/// Finds a sum that gives `table`, the values of `function`, for all pairs of
/// inputs. Fails unless `function` rounds a sum of two scaled inputs.
std::optional<ShiftedSum> fitShiftedSum(
	const Int8Function &function, ArrayRef<int8_t> table);

/// The i8 result of `sum` from the two entries that its inputs select.
Value createShiftedSum(OpBuilder &b, Location loc, const ShiftedSum &sum,
	Value first, Value second);

/// The scales a and b of clip(round(x * a + y * b)).
struct ScaledSum {
	float first, second;
	bool relu;
};

/// Finds scales for which Gemmini, which rounds x * a and y * b before it adds
/// them, stays within kMaxRoundedSumError of `table` for all pairs of inputs.
constexpr int kMaxRoundedSumError = 2;
std::optional<ScaledSum> fitRoundedSum(
	const Int8Function &function, ArrayRef<int8_t> table);

/// Replaces int8 elementwise steps on tensors with one pass through Gemmini's
/// accumulator, or else with 256-entry tables.
void populateInt8TablePatterns(RewritePatternSet &patterns);

} // namespace mlir::iree_compiler::Gemmini

#endif // MERLIN_DIALECT_GEMMINI_TRANSFORMS_INT8TABLE_H_
