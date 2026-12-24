// stress.cpp: simulate the stores that coverWithShiftedStores picks, and compare them with the model's requantization.
#include "ZeroPoint.h"
#include <cmath>
#include <cstdio>
#include <random>
using namespace mlir::iree_compiler::Gemmini;
int main() {
	std::mt19937 r(4); long checked = 0, wrong = 0;
	auto u = [&](double a, double b) { return std::uniform_real_distribution<>(a, b)(r); };
	for (double lo : {1e-4, 1e-3, 1e-2}) for (int kind = 0; kind < 3; ++kind) {
		int n = 1000, count[10] = {};
		for (int i = 0; i < n; ++i) {
			int zp = kind == 0 ? (r() & 1 ? -128 : 127) : kind == 1 ? int(r() % 21) - 10 : (r() & 1 ? 64 : -64), low = -128, high = 127;
			float so = u(.01, .2), si = std::exp(u(std::log(lo), std::log(lo * 10))) * so;
			auto s = coverWithShiftedStores(si, so, low - zp, high - zp, 8);
			++count[s ? s->size() : 9]; if (!s) continue;
			long top = 280 * so / si, step = top > 4000 ? 1 + r() % (top / 2000) : 1;
			for (long a = -top; a <= top; a += step) {
				float want = std::fmin(std::fmax(std::nearbyintf((float)a * si / so) + zp, low), high);
				auto out = [&](long v) { return std::min<long>(std::max<long>(v + zp, low), high); };
				long got = 0, start = low - zp; // the sum of table entries that SplitZeroPointPattern builds, in i8
				for (size_t j = 0; j < s->size(); ++j) {
					auto &t = (*s)[j]; long v = std::fmin(std::fmax(std::nearbyintf((float)(a + t.biasShift) * t.scale), -128), 127) - t.shift;
					got += out(std::min(std::max(v, start), t.end)) - (j ? out(start) : 0); start = t.end;
				}
				got = (signed char)got; ++checked; wrong += got != want;
			}
		}
		printf("scale %g..%g zp %s: stores 1:%d 2:%d 3:%d 4:%d 5-8:%d none:%d of %d\n", lo, lo * 10, kind == 0 ? "-128/127" : kind == 1 ? "-10..10" : "+-64", count[1], count[2], count[3], count[4], count[5] + count[6] + count[7] + count[8], count[9], n);
	}
	printf("checked %ld wrong %ld\n", checked, wrong);
}
