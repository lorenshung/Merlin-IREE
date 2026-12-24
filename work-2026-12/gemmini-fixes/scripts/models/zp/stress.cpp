// stress.cpp: simulate the stores that ExactStore.cpp picks, and compare them with the model's requantization at every
// accumulator value near a rounding boundary, and at spread-out values between them.
#include "ExactStore.h"
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
using namespace mlir::iree_compiler::Gemmini;
int main() {
	std::mt19937 r(4); long checked = 0, wrong = 0, oneScaleWrong = 0, sameShift = 0;
	auto u = [&](double a, double b) { return std::uniform_real_distribution<>(a, b)(r); };
	const int kinds[] = {0, 3, -64, 64, -128, 127};
	for (double lo : {1e-5, 1e-4, 1e-3, 1e-2}) for (int zp : kinds) {
		int n = 1500, low = -128, high = 127, count[4] = {}; // one store, 2 to 4, 5 to 14, none
		for (int i = 0; i < n; ++i) {
			float so = u(.01, .2), si = std::exp(u(std::log(lo), std::log(lo * 10))) * so;
			std::optional<float> one = zp ? std::nullopt : fitStoreScale(si, so);
			auto s = coverWithShiftedStores(si, so, low - zp, high - zp, 14); // the limit for a 3x3x16 kernel
			std::map<int32_t, float> scales;
			if (s) for (auto &t : *s) sameShift += scales.emplace(t.biasShift, t.scale).first->second != t.scale;
			++count[one ? 0 : !s ? 3 : s->size() == 1 ? 0 : s->size() < 5 ? 1 : 2];
			auto clip = [](float v) { return std::fmin(std::fmax(std::nearbyintf(v), -128), 127); };
			auto check = [&](long a) {
				float want = std::fmin(std::fmax(std::nearbyintf((float)a * si / so) + zp, low), high);
				if (!zp) oneScaleWrong += clip((float)a * (float)((double)si / so)) != want;
				if (one) { ++checked; wrong += clip((float)a * *one) != want; }
				if (!s) return;
				auto out = [&](long v) { return std::min<long>(std::max<long>(v + zp, low), high); };
				long got = 0, start = low - zp; // the sum of table entries that SplitInexactStorePattern builds, in i8
				for (size_t j = 0; j < s->size(); ++j) {
					auto &t = (*s)[j]; long v = clip((float)(a + t.biasShift) * t.scale) - t.shift;
					got += out(std::min(std::max(v, start), t.end)) - (j ? out(start) : 0); start = t.end;
				}
				++checked; wrong += (signed char)got != want;
			};
			double scale = (double)si / so;
			for (int k = low - zp - 2; k <= high - zp + 2; ++k) for (long a = std::lround((k - .5) / scale) - 3, e = a + 7; a < e; ++a) check(a);
			long top = 280 / scale; for (long a = -top; a <= top; a += std::max(1L, top / 997)) check(a);
		}
		printf("scale %g..%g zero point %d: one store %d, 2 to 4 %d, 5 to 14 %d, more %d of %d\n", lo, lo * 10, zp, count[0], count[1], count[2], count[3], n);
	}
	printf("checked %ld wrong %ld; one combined scale would get %ld wrong; %ld stores share a shift but not a scale\n", checked, wrong, oneScaleWrong, sameShift);
}
