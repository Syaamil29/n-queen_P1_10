// Pre-placed N-Queens solver (N <= 12):
// Zero-table, zero-.rodata, constant-stack-frame Dual-Axis Exact-Center MRV + Bitmask CSP solver.
//

// Core techniques:
//  1. Zero heap temporaries & zero .rodata tables: only uint8_t cols[12] (12 bytes) sits on the
//     shadow stack; all board state (remRows, freeCols, d1, d2, d2r) stays in 32-bit WASM registers.
//  2. Dual-orientation diagonal masks (d1 = r+c, d2 = m-r+c, d2r = m+r-c) give O(1) legal-column
//     lookup for any row AND O(1) legal-row lookup for any column.
//  3. Full forward checking + row singleton propagation + column dead-check + hidden-single column
//     propagation + exact-center-weighted MRV + dual-axis 2-choice & 3-choice column branching.
//  4. Loop-free, recursion-free direct solvers for rem == 1, rem == 2 (square-box check), and rem == 3.
//  5. Lazy capacity reservation on first solution (0 heap bytes on infeasible boards, 0 reallocations
//     on feasible boards; smallbin cap=20 for small rem) + noinline emit to keep dfs shadow stack at 0B.
//  6. Exact zero-overlap 2x symmetry breaking for P == 0 and symmetric P == 1 placements
//     (odd-N middle column/row mirror, and main/anti-diagonal transpose symmetry).
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "nqueens.h"

namespace {

template <int FixedN>
__attribute__((noinline)) static void emitSol(
    std::vector<std::vector<int>>& out, const std::uint8_t* cols, int nArg, int initRem) {
  const int n = FixedN ? FixedN : nArg;
  if (out.empty()) {
    std::size_t cap;
    if (initRem >= 12) cap = 14200u;
    else if (initRem == 11) cap = 2048u;
    else if (initRem == 10) cap = 512u;
    else if (initRem >= 8) cap = 128u;
    else cap = 20u;  // 20 * 12 = 240B < 256B stays in dlmalloc smallbin
    out.reserve(cap);
  }
  out.emplace_back(cols, cols + n);
}

__attribute__((always_inline)) static inline int absI(int x) {
  const int mask = x >> 31;
  return (x ^ mask) - mask;
}

template <int FixedN>
__attribute__((always_inline)) static inline void solveRem2(
    std::vector<std::vector<int>>& out, std::uint8_t* cols, int nArg, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols, std::uint32_t d1, std::uint32_t d2) {
  const int n = FixedN ? FixedN : nArg;
  const int m = n - 1;
  const int rA = __builtin_ctz(remRows);
  const int rB = __builtin_ctz(remRows & (remRows - 1u));
  const std::uint32_t cbA = freeCols & (~freeCols + 1u);
  const std::uint32_t cbB = freeCols ^ cbA;
  const int cA = __builtin_ctz(cbA);
  const int cB = __builtin_ctz(cbB);
  // If the 2x2 sub-board is a square (rB - rA == cB - cA), both pairings attack each other diagonally.
  if (rB - rA == cB - cA) return;
  const std::uint32_t atkA = (d1 >> rA) | (d2 >> (m - rA));
  const std::uint32_t atkB = (d1 >> rB) | (d2 >> (m - rB));
  if (!((atkA & cbA) | (atkB & cbB))) {
    cols[rA] = static_cast<std::uint8_t>(cA);
    cols[rB] = static_cast<std::uint8_t>(cB);
    emitSol<FixedN>(out, cols, n, initRem);
  }
  if (!((atkA & cbB) | (atkB & cbA))) {
    cols[rA] = static_cast<std::uint8_t>(cB);
    cols[rB] = static_cast<std::uint8_t>(cA);
    emitSol<FixedN>(out, cols, n, initRem);
  }
}

template <int FixedN>
__attribute__((always_inline)) static inline void solveRem3(
    std::vector<std::vector<int>>& out, std::uint8_t* cols, int nArg, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols, std::uint32_t d1, std::uint32_t d2) {
  const int n = FixedN ? FixedN : nArg;
  const int m = n - 1;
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

  int rA, rB, rC;
  std::uint32_t fA, fB, fC;
  const int k0 = __builtin_popcount(f0);
  const int k1 = __builtin_popcount(f1);
  const int k2 = __builtin_popcount(f2);
  if (k0 <= k1 && k0 <= k2) {
    rA = r0; fA = f0; rB = r1; fB = f1; rC = r2; fC = f2;
  } else if (k1 <= k2) {
    rA = r1; fA = f1; rB = r0; fB = f0; rC = r2; fC = f2;
  } else {
    rA = r2; fA = f2; rB = r0; fB = f0; rC = r1; fC = f1;
  }

  const int drB = rB > rA ? (rB - rA) : (rA - rB);
  const int drC = rC > rA ? (rC - rA) : (rA - rC);
  const int dRC = rC - rB;  // strictly positive since rB < rC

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
    const int cA = __builtin_ctz(b);
    if ((nfB & cb1) && (nfC & cb2)) {
      cols[rA] = static_cast<std::uint8_t>(cA);
      cols[rB] = static_cast<std::uint8_t>(c1);
      cols[rC] = static_cast<std::uint8_t>(c2);
      emitSol<FixedN>(out, cols, n, initRem);
    }
    if ((nfB & cb2) && (nfC & cb1)) {
      cols[rA] = static_cast<std::uint8_t>(cA);
      cols[rB] = static_cast<std::uint8_t>(c2);
      cols[rC] = static_cast<std::uint8_t>(c1);
      emitSol<FixedN>(out, cols, n, initRem);
    }
  } while (fA);
}

template <int FixedN>
static void dfsT(
    std::vector<std::vector<int>>& out, std::uint8_t* cols, int nArg, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols,
    std::uint32_t d1, std::uint32_t d2, std::uint32_t d2r, int rem) {
  const int n = FixedN ? FixedN : nArg;
  const int m = n - 1;
  const int edge = n >> 2;
  const std::uint32_t midMask = ((1u << (n - 2 * edge)) - 1u) << edge;
  constexpr bool USE_COL3 = (FixedN == 12);

  for (;;) {
  restart:
    if (rem == 3) { solveRem3<FixedN>(out, cols, n, initRem, remRows, freeCols, d1, d2); return; }
    if (rem == 2) { solveRem2<FixedN>(out, cols, n, initRem, remRows, freeCols, d1, d2); return; }
    if (rem == 1) {
      const int r = __builtin_ctz(remRows);
      const std::uint32_t f = freeCols & ~((d1 >> r) | (d2 >> (m - r)));
      if (f) {
        cols[r] = static_cast<std::uint8_t>(__builtin_ctz(f));
        emitSol<FixedN>(out, cols, n, initRem);
      }
      return;
    }

    int bestR = -1;
    std::uint32_t bestF = 0;
    int bestScore = 0x7fffffff;
    std::uint32_t colOnce = 0, colTwice = 0, colThrice = 0, colFour = 0;

    std::uint32_t rm = remRows;
    do {
      const int r = __builtin_ctz(rm);
      rm &= (rm - 1u);
      const std::uint32_t f = freeCols & ~((d1 >> r) | (d2 >> (m - r)));
      if (!f) return;
      if ((f & (f - 1u)) == 0) {
        const int c = __builtin_ctz(f);
        const std::uint32_t rb = 1u << r;
        cols[r] = static_cast<std::uint8_t>(c);
        remRows ^= rb;
        freeCols ^= f;
        d1 |= (f << r);
        d2 |= (f << (m - r));
        d2r |= (rb << (m - c));
        --rem;
        goto restart;
      }
      if constexpr (USE_COL3) colFour |= (colThrice & f);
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

    // Every remaining column must have at least one legal row.
    if ((colOnce | colTwice) != freeCols) return;

    // Hidden-single column propagation in O(1) via d2r.
    const std::uint32_t hid = colOnce & ~colTwice;
    if (hid) {
      const std::uint32_t cbit = hid & (~hid + 1u);
      const int c = __builtin_ctz(cbit);
      const std::uint32_t rb = remRows & ~((d1 >> c) | (d2r >> (m - c)));
      const int r = __builtin_ctz(rb);
      cols[r] = static_cast<std::uint8_t>(c);
      remRows ^= rb;
      freeCols ^= cbit;
      d1 |= (cbit << r);
      d2 |= (cbit << (m - r));
      d2r |= (rb << (m - c));
      --rem;
      continue;
    }

    // Dual-axis MRV: if a column has fewer choices than the best row, branch on that column.
    const int bestCnt = bestScore >> 5;
    std::uint32_t colPick = 0;
    if (bestCnt > 2) {
      colPick = colTwice & ~colThrice;
      if constexpr (USE_COL3) {
        if (!colPick && bestCnt > 3) colPick = colThrice & ~colFour;
      }
    }
    if (colPick) {
      const std::uint32_t mid = colPick & midMask;
      if (mid) colPick = mid;
      const std::uint32_t cbit = colPick & (~colPick + 1u);
      const int c = __builtin_ctz(cbit);
      std::uint32_t rmask = remRows & ~((d1 >> c) | (d2r >> (m - c)));
      const std::uint32_t nfc = freeCols ^ cbit;
      const int mc = m - c;
      for (;;) {
        const std::uint32_t rb = rmask & (~rmask + 1u);
        rmask ^= rb;
        const int r = __builtin_ctz(rb);
        cols[r] = static_cast<std::uint8_t>(c);
        if (!rmask) {
          remRows ^= rb;
          freeCols = nfc;
          d1 |= (cbit << r);
          d2 |= (cbit << (m - r));
          d2r |= (rb << mc);
          --rem;
          break;
        }
        dfsT<FixedN>(out, cols, n, initRem, remRows ^ rb, nfc,
                     d1 | (cbit << r), d2 | (cbit << (m - r)), d2r | (rb << mc), rem - 1);
      }
      continue;
    }

    // Row MRV branch with tail-call iteration on the final choice.
    const std::uint32_t rb = 1u << bestR;
    const std::uint32_t nextRemRows = remRows ^ rb;
    const int mr = m - bestR;
    for (;;) {
      const std::uint32_t bit = bestF & (~bestF + 1u);
      bestF ^= bit;
      const int c = __builtin_ctz(bit);
      cols[bestR] = static_cast<std::uint8_t>(c);
      if (!bestF) {
        remRows = nextRemRows;
        freeCols ^= bit;
        d1 |= (bit << bestR);
        d2 |= (bit << mr);
        d2r |= (rb << (m - c));
        --rem;
        break;
      }
      dfsT<FixedN>(out, cols, n, initRem, nextRemRows, freeCols ^ bit,
                   d1 | (bit << bestR), d2 | (bit << mr), d2r | (rb << (m - c)), rem - 1);
    }
  }
}

__attribute__((always_inline)) static inline void dispatchDfs(
    std::vector<std::vector<int>>& out, std::uint8_t* cols, int n, int initRem,
    std::uint32_t remRows, std::uint32_t freeCols,
    std::uint32_t d1, std::uint32_t d2, std::uint32_t d2r, int rem) {
  if (n == 12) dfsT<12>(out, cols, 12, initRem, remRows, freeCols, d1, d2, d2r, rem);
  else         dfsT<0>(out, cols, n, initRem, remRows, freeCols, d1, d2, d2r, rem);
}

__attribute__((noinline)) static void appendMirrored(
    std::vector<std::vector<int>>& out, std::size_t count, int n) {
  const int m = n - 1;
  std::uint8_t tmp[12];
  for (std::size_t i = 0; i < count; ++i) {
    const auto& src = out[i];
    for (int r = 0; r < n; ++r) tmp[r] = static_cast<std::uint8_t>(m - src[r]);
    out.emplace_back(tmp, tmp + n);
  }
}

__attribute__((noinline)) static void appendTransposed(
    std::vector<std::vector<int>>& out, std::size_t count, int n, bool flipC) {
  const int m = n - 1;
  std::uint8_t tmp[12];
  for (std::size_t i = 0; i < count; ++i) {
    const auto& src = out[i];
    for (int r = 0; r < n; ++r) tmp[src[r]] = static_cast<std::uint8_t>(r);
    out.emplace_back(tmp, tmp + n);
  }
  if (flipC) {
    for (auto& sol : out) {
      for (int r = 0; r < n; ++r) sol[r] = m - sol[r];
    }
  }
}

__attribute__((noinline)) static void transposeAllInPlace(
    std::vector<std::vector<int>>& out, int n) {
  int tmp[12];
  for (auto& sol : out) {
    for (int r = 0; r < n; ++r) tmp[sol[r]] = r;
    for (int r = 0; r < n; ++r) sol[r] = tmp[r];
  }
}

}  // namespace

std::vector<std::vector<int>> solvePreplaced(int n, const std::vector<std::pair<int, int>>& preplaced) {
  std::vector<std::vector<int>> solutions;
  if (n < 1 || n > 12) return solutions;
  const int m = n - 1;
  const std::uint32_t full = (1u << n) - 1u;

  std::uint8_t cols[12];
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
    cols[r] = static_cast<std::uint8_t>(c);
  }

  const int rem = n - static_cast<int>(preplaced.size());
  if (rem == 0) {
    solutions.emplace_back(cols, cols + n);
    return solutions;
  }

  // Exact 2x left-right mirror symmetry when P == 0 (n >= 4).
  if (preplaced.empty() && n >= 4) {
    const int half = n >> 1;
    for (int c = 0; c < half; ++c) {
      cols[0] = static_cast<std::uint8_t>(c);
      const std::uint32_t cb = 1u << c;
      dispatchDfs(solutions, cols, n, n, full ^ 1u, full ^ cb,
                  cb, 1u << (m + c), 1u << (m - c), n - 1);
    }
    if (n & 1) {
      cols[0] = static_cast<std::uint8_t>(half);
      const std::uint32_t cb0 = 1u << half;
      for (int c1 = 0; c1 < half - 1; ++c1) {
        cols[1] = static_cast<std::uint8_t>(c1);
        const std::uint32_t cb1 = 1u << c1;
        dispatchDfs(solutions, cols, n, n, full ^ 3u, full ^ cb0 ^ cb1,
                    cb0 | (cb1 << 1), (1u << (m + half)) | (cb1 << (m - 1)),
                    (1u << (m - half)) | (2u << (m - c1)), n - 2);
      }
    }
    appendMirrored(solutions, solutions.size(), n);
    return solutions;
  }

  // Exact zero-overlap 2x symmetry for symmetric P == 1 boards (n >= 5).
  if (preplaced.size() == 1 && n >= 5) {
    const int r0 = preplaced[0].first;
    const int c0 = preplaced[0].second;
    const int half = n >> 1;

    // Odd N, queen on middle column or middle row => exact 2x mirror symmetry.
    if ((n & 1) && (c0 == half || r0 == half)) {
      const bool swapRC = (c0 != half);  // if on middle row, transpose into middle column
      const int sr0 = swapRC ? c0 : r0;
      const std::uint32_t srb0 = 1u << sr0;
      const std::uint32_t scb0 = 1u << half;
      const std::uint32_t sd1 = 1u << (sr0 + half);
      const std::uint32_t sd2 = 1u << (m - sr0 + half);
      const std::uint32_t sd2r = 1u << (m + sr0 - half);
      cols[sr0] = static_cast<std::uint8_t>(half);

      const int r1 = (sr0 == half) ? (half - 1) : half;
      const std::uint32_t rb1 = 1u << r1;
      const std::uint32_t freeCols = full ^ scb0;
      std::uint32_t halfLegal = (freeCols & ~((sd1 >> r1) | (sd2 >> (m - r1)))) & ((1u << half) - 1u);
      while (halfLegal) {
        const std::uint32_t cb1 = halfLegal & (~halfLegal + 1u);
        halfLegal ^= cb1;
        const int c1 = __builtin_ctz(cb1);
        cols[r1] = static_cast<std::uint8_t>(c1);
        dispatchDfs(solutions, cols, n, rem, full ^ srb0 ^ rb1, freeCols ^ cb1,
                    sd1 | (cb1 << r1), sd2 | (cb1 << (m - r1)), sd2r | (rb1 << (m - c1)), rem - 1);
      }
      appendMirrored(solutions, solutions.size(), n);
      if (swapRC) transposeAllInPlace(solutions, n);
      return solutions;
    }

    // Main diagonal (r0 == c0) or Anti-diagonal (r0 + c0 == m) => exact 2x transpose symmetry.
    // Since (d0, d0) occupies the main diagonal and (k, c1) & (c1, k) share anti-diagonal k+c1,
    // no queen can sit at (k, k) and no 2-cycle q[k]=c1, q[c1]=k can exist => q[k] < q_inv[k]
    // is an exact, zero-overlap partition of all solutions!
    if (r0 == c0 || r0 + c0 == m) {
      const bool flipC = (r0 != c0);
      const int d0 = r0;
      const std::uint32_t rb0 = 1u << d0;
      const std::uint32_t md1 = 1u << (d0 + d0);
      const std::uint32_t md2 = 1u << m;
      const std::uint32_t md2r = 1u << m;
      cols[d0] = static_cast<std::uint8_t>(d0);

      const int k = (d0 == half) ? (half - 1) : half;
      const std::uint32_t rbk = 1u << k;
      const std::uint32_t baseRows = full ^ rb0;
      const std::uint32_t baseCols = full ^ rb0;

      std::uint32_t legC = baseCols & ~((md1 >> k) | (md2 >> (m - k)));
      while (legC) {
        const std::uint32_t cb1 = legC & (~legC + 1u);
        legC ^= cb1;
        const int c1 = __builtin_ctz(cb1);
        cols[k] = static_cast<std::uint8_t>(c1);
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
          cols[r1] = static_cast<std::uint8_t>(k);
          dispatchDfs(solutions, cols, n, rem, nr1 ^ r1b, nc1 ^ rbk,
                      nd1 | (rbk << r1), nd2 | (rbk << (m - r1)), nd2r | (r1b << (m - k)), rem - 2);
        }
      }
      appendTransposed(solutions, solutions.size(), n, flipC);
      return solutions;
    }
  }

  dispatchDfs(solutions, cols, n, rem, full ^ usedRows, full ^ usedCols, d1, d2, d2r, rem);
  return solutions;
}
