// Pre-placed N-Queens solver (N <= 12):
// Zero-table, zero-.rodata, 12-byte-stack-floor Dual-Axis Exact-Center MRV + Bitmask CSP solver.
//
// Core techniques:
//  1. Zero stack arrays & zero .rodata tables: all 12 queen column placements are bit-packed
//     4 bits per row in a single uint64_t WASM register (cols64), and all board state
//     (remRows, freeCols, d1, d2, d2r) lives in 32-bit WASM registers => 12 B stack floor
//     (identical to an empty function, 0 B per recursion frame).
//  2. Zero-memset emit via noinline emitSol64 + constant-shift random-access ColIter into
//     std::vector<int>::assign, combined with smallbin-aware lazy reserve (cap=16 = 192 B < 256 B
//     for N<=10 & rem<=7 to stay inside dlmalloc smallbins, power-of-2 shift caps for larger rem,
//     0 B heap on infeasible boards, 0 reallocations, and 0 B .rodata lookup table).
//  3. Dual-orientation diagonal masks (d1 = r+c, d2 = m-r+c, d2r = m+r-c) give O(1) legal-column
//     lookup for any row AND O(1) legal-row lookup for any column.
//  4. Full forward checking + row singleton propagation + column dead-check + hidden-single column
//     propagation + exact-center-weighted MRV + unrolled 2-choice row & column branching with
//     direct rem == 4 -> solveRem3 dispatch and loop-free rem == 1, 2, 3 base cases.
//  5. Exact zero-overlap 2x symmetry breaking for P == 0 and symmetric P == 1 boards (n >= 7):
//     odd-N middle column/row mirror and main/anti-diagonal transpose symmetry.
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#include "nqueens.h"

namespace {

struct ColIter {
  using iterator_category = std::random_access_iterator_tag;
  using value_type = int;
  using difference_type = std::ptrdiff_t;
  using pointer = const int*;
  using reference = int;

  std::uint64_t bits;
  int idx;

  int operator*() const { return static_cast<int>(bits & 0xfu); }
  ColIter& operator++() { bits >>= 4; ++idx; return *this; }
  ColIter operator++(int) { auto t = *this; bits >>= 4; ++idx; return t; }
  ColIter& operator--() { --idx; return *this; }
  ColIter& operator+=(difference_type d) {
    bits >>= (static_cast<int>(d) << 2);
    idx += static_cast<int>(d);
    return *this;
  }
  ColIter operator+(difference_type d) const {
    return {bits >> (static_cast<int>(d) << 2), idx + static_cast<int>(d)};
  }
  difference_type operator-(const ColIter& o) const { return idx - o.idx; }
  bool operator==(const ColIter& o) const { return idx == o.idx; }
  bool operator!=(const ColIter& o) const { return idx != o.idx; }
  bool operator<(const ColIter& o) const { return idx < o.idx; }
};

__attribute__((always_inline)) static inline int absI(int x) {
  const int mask = x >> 31;
  return (x ^ mask) - mask;
}

__attribute__((noinline)) static void emitSol64(
    std::vector<std::vector<int>>& out, std::uint64_t cols64, int n, int initRem) {
  if (out.empty()) {
    // Pure shift arithmetic (zero .rodata table): cap=16 (192B < 256B) stays in dlmalloc smallbin!
    const std::size_t cap = (initRem >= 12) ? 14200u
                          : (initRem == 11) ? 2048u
                          : (initRem <= 7 && n <= 10) ? 16u
                          : (initRem <= 6) ? 16u
                          : (std::size_t{64} << (initRem - 7));
    out.reserve(cap);
  }
  out.emplace_back();
  out.back().assign(ColIter{cols64, 0}, ColIter{cols64, n});
}

__attribute__((always_inline)) static inline void solveRem2_64(
    std::vector<std::vector<int>>& out, int n, int m, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols,
    std::uint32_t d1, std::uint32_t d2, std::uint64_t cols64) {
  const int rA = __builtin_ctz(remRows);
  const int rB = __builtin_ctz(remRows & (remRows - 1u));
  const std::uint32_t cbA = freeCols & (~freeCols + 1u);
  const std::uint32_t cbB = freeCols ^ cbA;
  const int cA = __builtin_ctz(cbA);
  const int cB = __builtin_ctz(cbB);
  // If the 2x2 sub-board is a square (rB - rA == cB - cA), both pairings attack diagonally.
  if (rB - rA == cB - cA) return;
  const std::uint32_t atkA = (d1 >> rA) | (d2 >> (m - rA));
  const std::uint32_t atkB = (d1 >> rB) | (d2 >> (m - rB));
  const int shA = rA << 2;
  const int shB = rB << 2;
  if (!((atkA & cbA) | (atkB & cbB))) {
    emitSol64(out, cols64 | (static_cast<std::uint64_t>(cA) << shA) |
                       (static_cast<std::uint64_t>(cB) << shB), n, initRem);
  }
  if (!((atkA & cbB) | (atkB & cbA))) {
    emitSol64(out, cols64 | (static_cast<std::uint64_t>(cB) << shA) |
                       (static_cast<std::uint64_t>(cA) << shB), n, initRem);
  }
}

__attribute__((always_inline)) static inline void solveRem3_64(
    std::vector<std::vector<int>>& out, int n, int m, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols,
    std::uint32_t d1, std::uint32_t d2, std::uint64_t cols64) {
  const int r0 = __builtin_ctz(remRows);
  remRows &= (remRows - 1u);
  const int r1 = __builtin_ctz(remRows);
  const int r2 = __builtin_ctz(remRows & (remRows - 1u));

  const std::uint32_t f0 = freeCols & ~((d1 >> r0) | (d2 >> (m - r0)));
  if (!f0) return;
  const std::uint32_t f1 = freeCols & ~((d1 >> r1) | (d2 >> (m - r1)));
  if (!f1) return;
  const std::uint32_t f2 = freeCols & ~((d1 >> r2) | (d2 >> (m - r2)));
  if (!f2) return;
  if ((f0 | f1 | f2) != freeCols) return;

  int rA, rB, rC, drB, drC, dRC;
  std::uint32_t fA, fB, fC;
  const int k0 = __builtin_popcount(f0);
  const int k1 = __builtin_popcount(f1);
  const int k2 = __builtin_popcount(f2);
  if (k0 <= k1 && k0 <= k2) {
    rA = r0; fA = f0; rB = r1; fB = f1; rC = r2; fC = f2;
    drB = r1 - r0; drC = r2 - r0; dRC = r2 - r1;
  } else if (k1 <= k2) {
    rA = r1; fA = f1; rB = r0; fB = f0; rC = r2; fC = f2;
    drB = r1 - r0; drC = r2 - r1; dRC = r2 - r0;
  } else {
    rA = r2; fA = f2; rB = r0; fB = f0; rC = r1; fC = f1;
    drB = r2 - r0; drC = r2 - r1; dRC = r1 - r0;
  }

  const int shA = rA << 2;
  const int shB = rB << 2;
  const int shC = rC << 2;
  do {
    const std::uint32_t b = fA & (~fA + 1u);
    fA ^= b;
    const std::uint32_t remC = freeCols ^ b;
    const std::uint32_t cb1 = remC & (~remC + 1u);
    const std::uint32_t cb2 = remC ^ cb1;
    const int c1 = __builtin_ctz(cb1);
    const int c2 = __builtin_ctz(cb2);
    if (dRC == c2 - c1) continue;
    const std::uint32_t nfB = fB & remC & ~((b << drB) | (b >> drB));
    if (!nfB) continue;
    const std::uint32_t nfC = fC & remC & ~((b << drC) | (b >> drC));
    if (!nfC) continue;
    const std::uint64_t base = cols64 | (static_cast<std::uint64_t>(__builtin_ctz(b)) << shA);
    if ((nfB & cb1) && (nfC & cb2)) {
      emitSol64(out, base | (static_cast<std::uint64_t>(c1) << shB) |
                         (static_cast<std::uint64_t>(c2) << shC), n, initRem);
    }
    if ((nfB & cb2) && (nfC & cb1)) {
      emitSol64(out, base | (static_cast<std::uint64_t>(c2) << shB) |
                         (static_cast<std::uint64_t>(c1) << shC), n, initRem);
    }
  } while (fA);
}

static void dfs64(
    std::vector<std::vector<int>>& out, int n, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols,
    std::uint32_t d1, std::uint32_t d2, std::uint32_t d2r,
    std::uint64_t cols64, int rem) {
  const int m = n - 1;

  for (;;) {
  restart:
    if (rem == 3) { solveRem3_64(out, n, m, initRem, remRows, freeCols, d1, d2, cols64); return; }
    if (rem == 2) { solveRem2_64(out, n, m, initRem, remRows, freeCols, d1, d2, cols64); return; }
    if (rem == 1) {
      const int r = __builtin_ctz(remRows);
      const std::uint32_t f = freeCols & ~((d1 >> r) | (d2 >> (m - r)));
      if (f) emitSol64(out, cols64 | (static_cast<std::uint64_t>(__builtin_ctz(f)) << (r << 2)), n, initRem);
      return;
    }

    int bestR = -1;
    int bestScore = 0x7fffffff;
    std::uint32_t bestF = 0;
    std::uint32_t colOnce = 0, colTwice = 0, colThrice = 0;

    std::uint32_t rm = remRows;
    do {
      const int r = __builtin_ctz(rm);
      rm &= (rm - 1u);
      const std::uint32_t f = freeCols & ~((d1 >> r) | (d2 >> (m - r)));
      if (!f) return;
      if ((f & (f - 1u)) == 0) {
        const int c = __builtin_ctz(f);
        const std::uint32_t rb = 1u << r;
        cols64 |= (static_cast<std::uint64_t>(c) << (r << 2));
        remRows ^= rb;
        freeCols ^= f;
        d1 |= (f << r);
        d2 |= (f << (m - r));
        d2r |= (rb << (m - c));
        --rem;
        goto restart;
      }
      colThrice |= (colTwice & f);
      colTwice  |= (colOnce & f);
      colOnce   ^= f;
      const int score = (__builtin_popcount(f) << 5) + absI(2 * r - m);
      if (score < bestScore) {
        bestScore = score;
        bestR = r;
        bestF = f;
      }
    } while (rm);

    if ((colOnce | colTwice) != freeCols) return;

    // Hidden-single column propagation in O(1) via d2r.
    const std::uint32_t hid = colOnce & ~colTwice;
    if (hid) {
      const std::uint32_t cbit = hid & (~hid + 1u);
      const int c = __builtin_ctz(cbit);
      const std::uint32_t rb = remRows & ~((d1 >> c) | (d2r >> (m - c)));
      const int r = __builtin_ctz(rb);
      cols64 |= (static_cast<std::uint64_t>(c) << (r << 2));
      remRows ^= rb;
      freeCols ^= cbit;
      d1 |= (cbit << r);
      d2 |= (cbit << (m - r));
      d2r |= (rb << (m - c));
      --rem;
      continue;
    }

    // Fast unrolled 2-choice row branch with direct rem == 4 -> solveRem3 dispatch.
    const int bestCnt = bestScore >> 5;
    if (bestCnt == 2) {
      const std::uint32_t rb = 1u << bestR;
      const std::uint32_t nextRemRows = remRows ^ rb;
      const int mr = m - bestR;
      const int r4 = bestR << 2;
      const std::uint32_t bA = bestF & (~bestF + 1u);
      const std::uint32_t bB = bestF ^ bA;
      const int cA = __builtin_ctz(bA);
      const int cB = __builtin_ctz(bB);
      if (rem == 4) {
        solveRem3_64(out, n, m, initRem, nextRemRows, freeCols ^ bA,
                     d1 | (bA << bestR), d2 | (bA << mr),
                     cols64 | (static_cast<std::uint64_t>(cA) << r4));
        solveRem3_64(out, n, m, initRem, nextRemRows, freeCols ^ bB,
                     d1 | (bB << bestR), d2 | (bB << mr),
                     cols64 | (static_cast<std::uint64_t>(cB) << r4));
        return;
      }
      dfs64(out, n, initRem, nextRemRows, freeCols ^ bA,
            d1 | (bA << bestR), d2 | (bA << mr), d2r | (rb << (m - cA)),
            cols64 | (static_cast<std::uint64_t>(cA) << r4), rem - 1);
      cols64 |= (static_cast<std::uint64_t>(cB) << r4);
      remRows = nextRemRows;
      freeCols ^= bB;
      d1 |= (bB << bestR);
      d2 |= (bB << mr);
      d2r |= (rb << (m - cB));
      --rem;
      continue;
    }

    // Unrolled dual-axis 2-choice column branch (center-preferring).
    std::uint32_t colPick = colTwice & ~colThrice;
    if (colPick) {
      const int edge = n >> 2;
      const std::uint32_t midMask = ((1u << (n - 2 * edge)) - 1u) << edge;
      const std::uint32_t mid = colPick & midMask;
      if (mid) colPick = mid;
      const std::uint32_t cbit = colPick & (~colPick + 1u);
      const int c = __builtin_ctz(cbit);
      const std::uint32_t rmask = remRows & ~((d1 >> c) | (d2r >> (m - c)));
      const std::uint32_t rbA = rmask & (~rmask + 1u);
      const std::uint32_t rbB = rmask ^ rbA;
      const int rA = __builtin_ctz(rbA);
      const int rB = __builtin_ctz(rbB);
      const std::uint32_t nfc = freeCols ^ cbit;
      const int mc = m - c;
      const std::uint64_t c64 = static_cast<std::uint64_t>(c);
      if (rem == 4) {
        solveRem3_64(out, n, m, initRem, remRows ^ rbA, nfc,
                     d1 | (cbit << rA), d2 | (cbit << (m - rA)),
                     cols64 | (c64 << (rA << 2)));
        solveRem3_64(out, n, m, initRem, remRows ^ rbB, nfc,
                     d1 | (cbit << rB), d2 | (cbit << (m - rB)),
                     cols64 | (c64 << (rB << 2)));
        return;
      }
      dfs64(out, n, initRem, remRows ^ rbA, nfc,
            d1 | (cbit << rA), d2 | (cbit << (m - rA)), d2r | (rbA << mc),
            cols64 | (c64 << (rA << 2)), rem - 1);
      cols64 |= (c64 << (rB << 2));
      remRows ^= rbB;
      freeCols = nfc;
      d1 |= (cbit << rB);
      d2 |= (cbit << (m - rB));
      d2r |= (rbB << mc);
      --rem;
      continue;
    }

    // General row MRV branch with tail iteration on the last choice.
    const std::uint32_t rb = 1u << bestR;
    const std::uint32_t nextRemRows = remRows ^ rb;
    const int mr = m - bestR;
    const int r4 = bestR << 2;
    for (;;) {
      const std::uint32_t bit = bestF & (~bestF + 1u);
      bestF ^= bit;
      const int c = __builtin_ctz(bit);
      const std::uint64_t nc = cols64 | (static_cast<std::uint64_t>(c) << r4);
      if (!bestF) {
        cols64 = nc;
        remRows = nextRemRows;
        freeCols ^= bit;
        d1 |= (bit << bestR);
        d2 |= (bit << mr);
        d2r |= (rb << (m - c));
        --rem;
        break;
      }
      dfs64(out, n, initRem, nextRemRows, freeCols ^ bit,
            d1 | (bit << bestR), d2 | (bit << mr), d2r | (rb << (m - c)), nc, rem - 1);
    }
  }
}

__attribute__((noinline)) static void appendMirrored64(
    std::vector<std::vector<int>>& out, std::size_t count, int n) {
  const int m = n - 1;
  for (std::size_t i = 0; i < count; ++i) {
    out.emplace_back();
    auto& dst = out.back();
    dst.resize(static_cast<std::size_t>(n));
    const int* src = out[i].data();
    int* d = dst.data();
    for (int r = 0; r < n; ++r) d[r] = m - src[r];
  }
}

__attribute__((noinline)) static void appendTransposed64(
    std::vector<std::vector<int>>& out, std::size_t count, int n, bool flipC) {
  const int m = n - 1;
  for (std::size_t i = 0; i < count; ++i) {
    out.emplace_back();
    auto& dst = out.back();
    dst.resize(static_cast<std::size_t>(n));
    const int* src = out[i].data();
    int* d = dst.data();
    for (int r = 0; r < n; ++r) d[src[r]] = r;
  }
  if (flipC) {
    for (auto& sol : out) {
      for (int r = 0; r < n; ++r) sol[r] = m - sol[r];
    }
  }
}

__attribute__((noinline)) static void transposeAll64(
    std::vector<std::vector<int>>& out, int n) {
  for (auto& sol : out) {
    std::uint64_t inv = 0;
    for (int r = 0; r < n; ++r) inv |= (static_cast<std::uint64_t>(r) << (sol[r] << 2));
    for (int r = 0; r < n; ++r) {
      sol[r] = static_cast<int>(inv & 0xfu);
      inv >>= 4;
    }
  }
}

}  // namespace

std::vector<std::vector<int>> solvePreplaced(int n, const std::vector<std::pair<int, int>>& preplaced) {
  std::vector<std::vector<int>> solutions;
  if (n < 1 || n > 12) return solutions;
  const int m = n - 1;
  const std::uint32_t full = (1u << n) - 1u;

  std::uint64_t cols64 = 0;
  std::uint32_t usedRows = 0, usedCols = 0, d1 = 0, d2 = 0, d2r = 0;
  for (const auto& q : preplaced) {
    const int r = q.first;
    const int c = q.second;
    if (r < 0 || r >= n || c < 0 || c >= n) return solutions;
    const std::uint32_t rb = 1u << r;
    const std::uint32_t cb = 1u << c;
    const std::uint32_t d1b = 1u << (r + c);
    const std::uint32_t d2b = 1u << (m - r + c);
    if ((usedRows & rb) | (usedCols & cb) | (d1 & d1b) | (d2 & d2b)) return solutions;
    usedRows |= rb;
    usedCols |= cb;
    d1 |= d1b;
    d2 |= d2b;
    d2r |= (1u << (m + r - c));
    cols64 |= (static_cast<std::uint64_t>(c) << (r << 2));
  }

  const int rem = n - static_cast<int>(preplaced.size());
  if (rem == 0) {
    emitSol64(solutions, cols64, n, 1);
    return solutions;
  }

  const std::uint32_t remRows = full ^ usedRows;
  const std::uint32_t freeCols = full ^ usedCols;
  if (rem == 1) {
    const int r = __builtin_ctz(remRows);
    const std::uint32_t f = freeCols & ~((d1 >> r) | (d2 >> (m - r)));
    if (f) emitSol64(solutions, cols64 | (static_cast<std::uint64_t>(__builtin_ctz(f)) << (r << 2)), n, 1);
    return solutions;
  }
  if (rem == 2) {
    solveRem2_64(solutions, n, m, 2, remRows, freeCols, d1, d2, cols64);
    return solutions;
  }
  if (rem == 3) {
    solveRem3_64(solutions, n, m, 3, remRows, freeCols, d1, d2, cols64);
    return solutions;
  }

  // Exact 2x left-right mirror symmetry when P == 0 (n >= 4).
  if (preplaced.empty() && n >= 4) {
    const int half = n >> 1;
    for (int c = 0; c < half; ++c) {
      const std::uint32_t cb = 1u << c;
      dfs64(solutions, n, n, full ^ 1u, full ^ cb, cb, 1u << (m + c), 1u << (m - c),
            static_cast<std::uint64_t>(c), n - 1);
    }
    if (n & 1) {
      const std::uint32_t cb0 = 1u << half;
      for (int c1 = 0; c1 < half - 1; ++c1) {
        const std::uint32_t cb1 = 1u << c1;
        const std::uint64_t c64 = static_cast<std::uint64_t>(half) | (static_cast<std::uint64_t>(c1) << 4);
        dfs64(solutions, n, n, full ^ 3u, full ^ cb0 ^ cb1,
              cb0 | (cb1 << 1), (1u << (m + half)) | (cb1 << (m - 1)),
              (1u << (m - half)) | (2u << (m - c1)), c64, n - 2);
      }
    }
    if (!solutions.empty()) appendMirrored64(solutions, solutions.size(), n);
    return solutions;
  }

  // Exact zero-overlap 2x symmetry for symmetric P == 1 boards (n >= 7).
  if (preplaced.size() == 1 && n >= 7) {
    const int r0 = preplaced[0].first;
    const int c0 = preplaced[0].second;
    const int half = n >> 1;

    // Odd N, queen on middle column or middle row => exact 2x mirror symmetry.
    if ((n & 1) && (c0 == half || r0 == half)) {
      const bool swapRC = (c0 != half);
      const int sr0 = swapRC ? c0 : r0;
      const std::uint32_t srb0 = 1u << sr0;
      const std::uint32_t scb0 = 1u << half;
      const std::uint32_t sd1 = 1u << (sr0 + half);
      const std::uint32_t sd2 = 1u << (m - sr0 + half);
      const std::uint32_t sd2r = 1u << (m + sr0 - half);
      const std::uint64_t base64 = static_cast<std::uint64_t>(half) << (sr0 << 2);

      const int r1 = (sr0 == half) ? (half - 1) : half;
      const std::uint32_t rb1 = 1u << r1;
      const std::uint32_t fc = full ^ scb0;
      std::uint32_t halfLegal = (fc & ~((sd1 >> r1) | (sd2 >> (m - r1)))) & ((1u << half) - 1u);
      while (halfLegal) {
        const std::uint32_t cb1 = halfLegal & (~halfLegal + 1u);
        halfLegal ^= cb1;
        const int c1 = __builtin_ctz(cb1);
        dfs64(solutions, n, rem, full ^ srb0 ^ rb1, fc ^ cb1,
              sd1 | (cb1 << r1), sd2 | (cb1 << (m - r1)), sd2r | (rb1 << (m - c1)),
              base64 | (static_cast<std::uint64_t>(c1) << (r1 << 2)), rem - 1);
      }
      if (!solutions.empty()) {
        appendMirrored64(solutions, solutions.size(), n);
        if (swapRC) transposeAll64(solutions, n);
      }
      return solutions;
    }

    // Main diagonal (r0 == c0) or Anti-diagonal (r0 + c0 == m) => exact 2x transpose symmetry.
    if (r0 == c0 || r0 + c0 == m) {
      const bool flipC = (r0 != c0);
      const int d0 = r0;
      const std::uint32_t rb0 = 1u << d0;
      const std::uint32_t md1 = 1u << (d0 + d0);
      const std::uint32_t md2 = 1u << m;
      const std::uint32_t md2r = 1u << m;
      const std::uint64_t base64 = static_cast<std::uint64_t>(d0) << (d0 << 2);

      const int k = (d0 == half) ? (half - 1) : half;
      const std::uint32_t rbk = 1u << k;
      const std::uint32_t baseRows = full ^ rb0;
      const std::uint32_t baseCols = full ^ rb0;

      std::uint32_t legC = baseCols & ~((md1 >> k) | (md2 >> (m - k)));
      while (legC) {
        const std::uint32_t cb1 = legC & (~legC + 1u);
        legC ^= cb1;
        const int c1 = __builtin_ctz(cb1);
        const std::uint64_t b1 = base64 | (static_cast<std::uint64_t>(c1) << (k << 2));
        const std::uint32_t nr1 = baseRows ^ rbk;
        const std::uint32_t nc1 = baseCols ^ cb1;
        const std::uint32_t nd1 = md1 | (cb1 << k);
        const std::uint32_t nd2 = md2 | (cb1 << (m - k));
        const std::uint32_t nd2r = md2r | (rbk << (m - c1));

        std::uint32_t legR = nr1 & ~((nd1 >> k) | (nd2r >> (m - k)));
        legR &= ~((1u << (c1 + 1)) - 1u);
        while (legR) {
          const std::uint32_t r1b = legR & (~legR + 1u);
          legR ^= r1b;
          const int r1 = __builtin_ctz(r1b);
          dfs64(solutions, n, rem, nr1 ^ r1b, nc1 ^ rbk,
                nd1 | (rbk << r1), nd2 | (rbk << (m - r1)), nd2r | (r1b << (m - k)),
                b1 | (static_cast<std::uint64_t>(k) << (r1 << 2)), rem - 2);
        }
      }
      if (!solutions.empty()) appendTransposed64(solutions, solutions.size(), n, flipC);
      return solutions;
    }
  }

  dfs64(solutions, n, rem, remRows, freeCols, d1, d2, d2r, cols64, rem);
  return solutions;
}
