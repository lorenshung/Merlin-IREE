#include "compiler/src/merlin/Dialect/Gemmini/Transforms/ExactStore.h"

#include <cmath>

#include "llvm/ADT/STLExtras.h"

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

struct Candidate {
	float scale;
	Boundaries stored;
};

/// The net scale and its neighbours. One rounding of a neighbour can match the
/// model's several roundings where the net scale does not. Empty if the
/// accumulator values of interest do not fit in an i32.
static llvm::SmallVector<Candidate> getCandidates(float scaleIn, float scaleOut) {
	float scale = static_cast<double>(scaleIn) / scaleOut;
	llvm::SmallVector<Candidate> candidates;
	if (!(scale > 0) || !std::isfinite(scale) || kMaxValue / scale >= 1 << 28)
		return candidates;
	candidates.push_back({scale, Boundaries(scale, 1.0f)});
	float down = scale, up = scale;
	for (int i = 0; i < 4; ++i) {
		down = std::nextafter(down, 0.0f);
		up = std::nextafter(up, INFINITY);
		candidates.push_back({down, Boundaries(down, 1.0f)});
		candidates.push_back({up, Boundaries(up, 1.0f)});
	}
	return candidates;
}

std::optional<float> fitStoreScale(float scaleIn, float scaleOut) {
	llvm::SmallVector<Candidate> candidates = getCandidates(scaleIn, scaleOut);
	if (candidates.empty())
		return std::nullopt;
	Boundaries wanted(scaleIn, scaleOut);
	for (auto &[scale, stored] : candidates) {
		int64_t value = -127;
		while (value <= 127 && stored[value] == wanted[value])
			++value;
		if (value > 127)
			return scale;
	}
	return std::nullopt;
}

std::optional<llvm::SmallVector<ShiftedStore>> coverWithShiftedStores(
	float scaleIn, float scaleOut, int64_t first, int64_t last,
	int64_t maxStores) {
	llvm::SmallVector<Candidate> candidates = getCandidates(scaleIn, scaleOut);
	if (candidates.empty() || first >= last || first < -kMaxShift ||
		last > kMaxShift)
		return std::nullopt;
	Boundaries wanted(scaleIn, scaleOut);
	llvm::SmallVector<ShiftedStore> stores;
	for (int64_t start = first; start < last; start = stores.back().end) {
		if (static_cast<int64_t>(stores.size()) == maxStores)
			return std::nullopt;
		ShiftedStore best{0, 0, 0, start};
		for (auto &[scale, stored] : candidates) {
			for (int64_t shift = -kMaxShift; shift <= kMaxShift; ++shift) {
				if (std::abs(start + 1 + shift) > 127)
					continue;
				// This bias makes the first boundary exact. Count how many of
				// the next ones it makes exact too.
				int64_t biasShift = stored[start + 1 + shift] - wanted[start + 1];
				if (llvm::any_of(stores, [&, scale = scale](const ShiftedStore &s) {
						return s.biasShift == biasShift && s.scale != scale;
					}))
					continue;
				int64_t end = start + 1;
				while (end < last && std::abs(end + 1 + shift) <= 127 &&
					stored[end + 1 + shift] - biasShift == wanted[end + 1])
					++end;
				if (end > best.end)
					best = {scale, shift, static_cast<int32_t>(biasShift), end};
			}
		}
		if (best.end == start)
			return std::nullopt;
		stores.push_back(best);
	}
	return stores;
}

} // namespace mlir::iree_compiler::Gemmini
