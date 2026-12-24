#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ZeroPoint.h"

#include <cmath>

namespace mlir::iree_compiler::Gemmini {

static constexpr int64_t kMaxShift = 255;
static constexpr int64_t kMaxValue = 127 + kMaxShift;

/// For each value in [-kMaxValue, kMaxValue], the smallest accumulator that
/// rounds to at least that value.
class Boundaries {
  public:
	Boundaries(float scaleIn, float scaleOut) {
		double scale = static_cast<double>(scaleIn) / scaleOut;
		for (int64_t value = -kMaxValue; value <= kMaxValue; ++value) {
			auto reaches = [&](int64_t acc) {
				float scaled = static_cast<float>(acc) * scaleIn / scaleOut;
				return std::nearbyintf(scaled) >= value;
			};
			int64_t acc = std::llround((value - 0.5) / scale);
			while (reaches(acc))
				--acc;
			while (!reaches(acc))
				++acc;
			accumulators.push_back(acc);
		}
	}
	int64_t operator[](int64_t value) const {
		return accumulators[value + kMaxValue];
	}

  private:
	llvm::SmallVector<int64_t> accumulators;
};

std::optional<llvm::SmallVector<ShiftedStore>> coverWithShiftedStores(
	float scaleIn, float scaleOut, int64_t first, int64_t last,
	int64_t maxStores) {
	float scale = static_cast<double>(scaleIn) / scaleOut;
	if (!(scale > 0) || kMaxValue / scale >= 1 << 28 || first >= last ||
		first < -kMaxShift || last > kMaxShift)
		return std::nullopt;
	Boundaries wanted(scaleIn, scaleOut);
	// One rounding of a nearby scale can match the two roundings of the model.
	float down = std::nextafter(scale, 0.0f), up = std::nextafter(scale, 1e9f);
	llvm::SmallVector<std::pair<float, Boundaries>> candidates;
	for (float s : {scale, down, up, std::nextafter(down, 0.0f),
			 std::nextafter(up, 1e9f)})
		candidates.emplace_back(s, Boundaries(s, 1.0f));

	llvm::SmallVector<ShiftedStore> stores;
	int64_t next = first + 1; // the lowest boundary that no store has yet
	while (true) {
		ShiftedStore best{scale, 0, 0, next};
		for (auto &[s, stored] : candidates) {
			for (int64_t shift = -kMaxShift; shift <= kMaxShift; ++shift) {
				int64_t biasShift = std::llround(shift / static_cast<double>(s));
				int64_t end = next;
				while (end <= last && std::abs(end + shift) <= 127 &&
					stored[end + shift] - biasShift == wanted[end])
					++end;
				if (end > best.end)
					best = {s, shift, static_cast<int32_t>(biasShift), end};
			}
		}
		// Neighbours share a boundary, so that the next store is exact there too.
		--best.end;
		bool isLast = best.end == last;
		if (best.end < next || (best.end == next && !isLast) ||
			(int64_t)stores.size() == maxStores)
			return std::nullopt;
		stores.push_back(best);
		if (isLast)
			return stores;
		next = best.end;
	}
}

} // namespace mlir::iree_compiler::Gemmini
