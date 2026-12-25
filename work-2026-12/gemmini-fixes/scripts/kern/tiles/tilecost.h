// Estimated cycles of a LOOP_WS matmul cut into I x J x K tiles (in blocks).
#include <algorithm>
#include <cstdint>
struct P { double l, s, b, h, o, w; };
// Memory requests to move one tile row of `n` bytes whose rows are `stride` apart, starting at byte `x`:
// chunks of at most 64 bytes, one request per 64-byte line touched.
static inline double req(int64_t x, int64_t n, bool aligned) {
  if (aligned && x % 64 == 0) return (n + 63) / 64;
  return n / 64 * 2 + (n % 64 > 0);
}
static double tilecost(int64_t M, int64_t N, int64_t K, int out, int64_t I, int64_t J, int64_t Q, const P &p) {
  const int64_t d = 16; double t = 0, pe = 0, ps = 0;
  auto cnt = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
  bool share = I * Q > 256 || J * Q > 256;
  int64_t I0 = cnt(M, I * d), J0 = cnt(N, J * d), K0 = cnt(K, Q * d);
  bool keepA = I0 * K0 <= 2, keepB = J0 * K0 <= 2;
  for (int64_t i = 0; i < M; i += I * d) for (int64_t j = 0; j < N; j += J * d) for (int64_t k = 0; k < K; k += Q * d) {
    int64_t m = std::min(I * d, M - i), n = std::min(J * d, N - j), q = std::min(Q * d, K - k);
    int64_t mb = cnt(m, d), nb = cnt(n, d), qb = cnt(q, d);
    double e = mb * nb * qb * d * (share ? p.h : 1) + p.o, r = 0, s = 0;
    if (!keepA || j == 0) r += p.l * m * req(k, q, K % 64 == 0) + p.b * (q < K ? m : 0);
    if (!keepB || i == 0) r += p.l * q * req(j, n, N % 64 == 0) + p.b * (n < N ? q : 0);
    if (k + Q * d >= K) s = m * (p.s * (out == 1 ? req(j, n, N % 64 == 0) : nb) + (n < N ? p.b : 0));
    t += std::max({pe, r, ps});  // Gemmini loads this tile while it computes the previous one
    pe = e; ps = s;
  }
  return t + pe + ps * p.w;
}
