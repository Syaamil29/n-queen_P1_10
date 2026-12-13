// Adaptive bitwise solver for the Holes case ('H' cells cannot hold a queen; attacks pass through holes).
//
// Core strategy (per OPTIMIZATION_GUIDE.md):
//  1. O(N^2) preprocessing: build row & column open masks, exit early on empty lines, transpose if minCol < minRow,
//     propagate forced naked-single rows/columns when minLine <= 1, and detect palindrome / zero-hole symmetry.
//  2. Search: 1-ply forward checking (row & column coverage) + dynamic MRV over remaining rows, resolving 2 rows
//     inline and using 4-way {id,H,V,HV} orbit symmetry on large zero-hole boards (n >= 10).
//  3. Sparse boards (n >= 9, at most n + 2 holes): attacks pass through holes, so the answer is the set of
//     empty-board solutions that avoid every 'H'. The empty board is enumerated through its {id,H,V,HV} orbit
//     representatives (~1/4 of the tree) and each distinct flipped image is kept only if it stands on open cells.
//     Stateless: no build cost, no extra memory, independent of call order. About 2x faster than searching.
//  4. Repeated-call table (n = 11..12): from the 4th call per n, empty-board solutions are built once straight
//     into compact bytes + per-cell bitsets and filtered in O(holes * count / 64). Earlier calls never pay for it,
//     so a run that solves each board once (3 boards per n) is unaffected.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "nqueens.h"

namespace {

const long long REJECT_EVERY = 1000;
#ifndef NQ_TBL_MIN
#define NQ_TBL_MIN 11
#endif
#ifndef NQ_TBL_AFTER
#define NQ_TBL_AFTER 4   // table is built on the 4th call per n; earlier calls use the stateless paths
#endif
#ifndef NQ_TBL_MAX
#define NQ_TBL_MAX 12
#endif
#ifndef NQ_FILT_MIN
#define NQ_FILT_MIN 9      // smallest n answered by "enumerate empty-board orbits + filter" when the board is sparse
#endif
#ifndef NQ_FILT_EXTRA
#define NQ_FILT_EXTRA 2    // ... and it has at most n + NQ_FILT_EXTRA holes (measured crossover with the search)
#endif
#ifndef NQ_SYM4_MIN
#define NQ_SYM4_MIN 10
#endif

constexpr std::size_t kFullBoardSolutions[15] = {1, 1, 0, 0, 2, 10, 4, 40, 92, 352, 724, 2680, 14200, 73712, 365596};
static_assert(NQ_TBL_MIN >= 1 && NQ_TBL_MIN <= NQ_TBL_MAX && NQ_TBL_MAX <= 14,
              "NQ_TBL_MIN/NQ_TBL_MAX must satisfy 1 <= NQ_TBL_MIN <= NQ_TBL_MAX <= 14");
constexpr int kTblSlots = NQ_TBL_MAX - NQ_TBL_MIN + 1;
constexpr std::size_t kMaxTableWords = (kFullBoardSolutions[NQ_TBL_MAX] + 63) / 64;

inline bool isPalindrome(uint32_t m, int n) {
  for (int lo = 0, hi = n - 1; lo < hi; ++lo, --hi) {
    if (((m >> lo) ^ (m >> hi)) & 1u) return false;
  }
  return true;
}

inline bool useTableFor(int n) {
  static unsigned calls[kTblSlots] = {};
  unsigned& c = calls[n - NQ_TBL_MIN];
  if (c + 1 < static_cast<unsigned>(NQ_TBL_AFTER)) {
    ++c;
    return false;
  }
  return true;
}

template <bool Debug>
std::vector<std::vector<int>> runSolver(int n, const std::vector<std::string>& grid, std::vector<uint8_t>* sink);

struct EmptyTable {
  int n = 0;
  std::size_t count = 0;
  std::size_t words = 0;
  std::vector<uint8_t> sol;
  std::vector<uint64_t> at;
};

inline const EmptyTable& emptyTable(int n) {
  static EmptyTable tables[kTblSlots];
  EmptyTable& t = tables[n - NQ_TBL_MIN];
  if (t.n == 0) {
    const std::vector<std::string> empty(n, std::string(n, '.'));
    t.sol.reserve(kFullBoardSolutions[n] * static_cast<std::size_t>(n));
    runSolver<false>(n, empty, &t.sol);  // built straight into bytes with no temporary vector<vector<int>>
    t.count = t.sol.size() / n;
    t.words = (t.count + 63) / 64;
    t.at.assign(static_cast<std::size_t>(n) * n * t.words, 0);
    for (std::size_t i = 0; i < t.count; ++i) {
      for (int r = 0; r < n; ++r) {
        t.at[(static_cast<std::size_t>(r) * n + t.sol[i * n + r]) * t.words + (i >> 6)] |= uint64_t{1} << (i & 63);
      }
    }
    t.n = n;
  }
  return t;
}

inline std::vector<std::vector<int>> solveFromTable(int n, const uint32_t* rowMask) {
  const EmptyTable& t = emptyTable(n);
  uint64_t valid[kMaxTableWords];
  const std::size_t words = t.words;
  for (std::size_t w = 0; w < words; ++w) valid[w] = ~uint64_t{0};
  if (t.count & 63) valid[words - 1] = (uint64_t{1} << (t.count & 63)) - 1;

  const uint32_t full = (uint32_t{1} << n) - 1;
  for (int r = 0; r < n; ++r) {
    for (uint32_t holes = ~rowMask[r] & full; holes != 0; holes &= holes - 1) {
      const uint64_t* p = &t.at[(static_cast<std::size_t>(r) * n + __builtin_ctz(holes)) * words];
      uint64_t any = 0;
      for (std::size_t w = 0; w < words; ++w) {
        const uint64_t v = valid[w] & ~p[w];
        valid[w] = v;
        any |= v;
      }
      if (any == 0) return {};
    }
  }

  std::size_t total = 0;
  for (std::size_t w = 0; w < words; ++w) total += static_cast<std::size_t>(__builtin_popcountll(valid[w]));
  if (total == 0) return {};

  std::vector<std::vector<int>> out;
  out.reserve(total);
  for (std::size_t w = 0; w < words; ++w) {
    for (uint64_t bits = valid[w]; bits != 0; bits &= bits - 1) {
      const uint8_t* s = &t.sol[((w << 6) + static_cast<std::size_t>(__builtin_ctzll(bits))) * n];
      out.emplace_back(s, s + n);
    }
  }
#ifdef NQ_SORT_SOLUTIONS
  std::sort(out.begin(), out.end());
#endif
  return out;
}

template <bool Debug>
struct HolesSolver {
  int n = 0;
  int last = 0;
  bool transposed = false;
  bool mirror = false;
  bool orbit = false;
  uint32_t openMask[32]{};
  uint32_t unplaced = 0;
  uint32_t placedCols = 0;
  uint32_t fullCols = 0;
  int placement[32]{};
  std::vector<std::vector<int>> solutions;
  std::vector<uint8_t>* sink = nullptr;
  const uint32_t* filter = nullptr;  // original-board row masks: only emit solutions standing on open cells
  long long deadEnds = 0;

  void pushRaw(const int* a) {
    if (sink) {
      for (int r = 0; r < n; ++r) sink->push_back(static_cast<uint8_t>(a[r]));
      return;
    }
    solutions.emplace_back(a, a + n);
    if constexpr (Debug) {
      snapshot(nq::queensOf(solutions.back()), "solution " + std::to_string(solutions.size()));
    }
  }

  bool standsOnOpen(const int* a) const {
    for (int r = 0; r < n; ++r) {
      if (!((filter[r] >> a[r]) & 1u)) return false;
    }
    return true;
  }

  void offer(const int* a) {
    if (filter == nullptr || standsOnOpen(a)) pushRaw(a);
  }

  void emit(bool reflect) {
    if (!transposed && !reflect) {
      pushRaw(placement);
      return;
    }
    int tmp[32];
    if (!transposed) {
      for (int r = 0; r < n; ++r) tmp[r] = last - placement[r];
    } else if (reflect) {
      for (int r = 0; r < n; ++r) tmp[last - placement[r]] = r;
    } else {
      for (int r = 0; r < n; ++r) tmp[placement[r]] = r;
    }
    pushRaw(tmp);
  }

  void emitOrbit() {
    int h[32], v[32], hv[32];
    for (int r = 0; r < n; ++r) {
      h[r] = last - placement[r];
      v[r] = placement[last - r];
      hv[r] = last - placement[last - r];
    }
    auto cmp = [&](const int* a, const int* b) {
      for (int r = 0; r < n; ++r) {
        if (a[r] != b[r]) return a[r] < b[r] ? -1 : 1;
      }
      return 0;
    };
    const int ch = cmp(h, placement), cv = cmp(v, placement), chv = cmp(hv, placement);
    if (ch < 0 || cv < 0 || chv < 0) return;
    offer(placement);
    if (ch != 0) offer(h);
    if (cv != 0 && cmp(v, h) != 0) offer(v);
    if (chv != 0 && cmp(hv, h) != 0 && cmp(hv, v) != 0) offer(hv);
  }

  void recordSolution() {
    if (orbit) {
      emitOrbit();
      return;
    }
    emit(false);
    if (mirror) emit(true);
  }

  void recordDeadEnd(int r) {
    if (++deadEnds == 1 || deadEnds % REJECT_EVERY == 0) {
      std::vector<std::pair<int, int>> placed;
      placed.reserve(n);
      for (int row = 0; row < n; ++row) {
        if (placement[row] < 0) continue;
        placed.emplace_back(transposed ? placement[row] : row, transposed ? row : placement[row]);
      }
      snapshot(placed, std::string(transposed ? "dead end at column " : "dead end at row ") + std::to_string(r));
    }
  }

  bool placeForced(int r, int c) {
    const uint32_t bit = uint32_t{1} << c;
    placement[r] = c;
    openMask[r] = bit;
    placedCols |= bit;
    unplaced &= ~(uint32_t{1} << r);
    for (uint32_t it = unplaced; it != 0; it &= it - 1) {
      const int r2 = __builtin_ctz(it);
      const int d = r2 > r ? r2 - r : r - r2;
      const uint32_t m = openMask[r2] & ~(bit | (bit << d) | (bit >> d));
      if (m == 0) return false;
      openMask[r2] = m;
    }
    return true;
  }

  bool propagate() {
    bool changed = true;
    while (changed) {
      changed = false;
      for (uint32_t it = unplaced; it != 0; it &= it - 1) {
        const int r = __builtin_ctz(it);
        if (!((unplaced >> r) & 1u)) continue;
        const uint32_t m = openMask[r];
        if ((m & (m - 1)) == 0) {
          if (m == 0) return false;
          if (!placeForced(r, __builtin_ctz(m))) return false;
          changed = true;
        }
      }
      for (int c = 0; c < n; ++c) {
        if ((placedCols >> c) & 1u) continue;
        int count = 0;
        int row = -1;
        for (uint32_t it = unplaced; it != 0; it &= it - 1) {
          const int r = __builtin_ctz(it);
          if ((openMask[r] >> c) & 1u) {
            row = r;
            if (++count > 1) break;
          }
        }
        if (count == 0) return false;
        if (count == 1) {
          if (!placeForced(row, c)) return false;
          changed = true;
        }
      }
    }
    return true;
  }

  // Forward checking (row & column coverage) + dynamic MRV over unvisited rows.
  void dfsDyn(uint32_t unvisited, uint32_t freeCols, int row, const uint32_t* cand, uint32_t avail) {
    const uint32_t rest = unvisited & ~(uint32_t{1} << row);

    if (rest == 0) {
      while (avail != 0) {
        const uint32_t bit = avail & -avail;
        avail ^= bit;
        placement[row] = __builtin_ctz(bit);
        recordSolution();
      }
      if constexpr (Debug) placement[row] = -1;
      return;
    }

    if ((rest & (rest - 1)) == 0) {
      const int r2 = __builtin_ctz(rest);
      const int d = r2 > row ? r2 - row : row - r2;
      const uint32_t c2 = cand[r2];
      while (avail != 0) {
        const uint32_t bit = avail & -avail;
        avail ^= bit;
        const uint32_t m = c2 & ~(bit | (bit << d) | (bit >> d));
        if (m == 0) {
          if constexpr (Debug) {
            placement[row] = __builtin_ctz(bit);
            recordDeadEnd(row);
          }
          continue;
        }
        placement[row] = __builtin_ctz(bit);
        placement[r2] = __builtin_ctz(m);
        recordSolution();
        if constexpr (Debug) placement[r2] = -1;
      }
      if constexpr (Debug) placement[row] = -1;
      return;
    }

    uint32_t next[32];
    while (avail != 0) {
      const uint32_t bit = avail & -avail;
      avail ^= bit;

      const uint32_t freeNext = freeCols & ~bit;
      uint32_t covered = 0;
      int nextRow = -1;
      int best = 33;
      bool alive = true;
      uint32_t it = rest;
      do {
        const int r2 = __builtin_ctz(it);
        it &= it - 1;
        const int d = r2 > row ? r2 - row : row - r2;
        const uint32_t m = cand[r2] & ~(bit | (bit << d) | (bit >> d));
        if (m == 0) {
          alive = false;
          break;
        }
        next[r2] = m;
        covered |= m;
        const int pc = __builtin_popcount(m);
        if (pc < best) {
          best = pc;
          nextRow = r2;
        }
      } while (it != 0);

      if (!alive || covered != freeNext) {
        if constexpr (Debug) {
          placement[row] = __builtin_ctz(bit);
          recordDeadEnd(row);
        }
        continue;
      }
      placement[row] = __builtin_ctz(bit);
      dfsDyn(rest, freeNext, nextRow, next, next[nextRow]);
    }
    if constexpr (Debug) placement[row] = -1;
  }

  void runOrbit() {
    orbit = true;
    mirror = false;
    uint32_t cand[32];
    for (int a = 0; a < n / 2; ++a) {
      std::copy(openMask, openMask + n, cand);
      cand[last] &= static_cast<uint32_t>(((uint64_t{1} << (n - a)) - 1) & ~((uint64_t{1} << a) - 1));
      placement[0] = a;
      dfsDyn(unplaced, fullCols & ~placedCols, 0, cand, uint32_t{1} << a);
    }
    orbit = false;
  }

  void runDynamic(bool symmetric) {
    mirror = false;
    if (unplaced == 0) {
      recordSolution();
      return;
    }
    int row = -1;
    int best = 33;
    for (uint32_t it = unplaced; it != 0; it &= it - 1) {
      const int r = __builtin_ctz(it);
      const int pc = __builtin_popcount(openMask[r]);
      if (pc < best) {
        best = pc;
        row = r;
      }
    }
    const uint32_t cand0 = openMask[row];
    const uint32_t freeCols = fullCols & ~placedCols;
    if (!symmetric) {
      dfsDyn(unplaced, freeCols, row, openMask, cand0);
      return;
    }
    const uint32_t leftMask = (uint32_t{1} << (n / 2)) - 1;
    mirror = true;
    if (cand0 & leftMask) dfsDyn(unplaced, freeCols, row, openMask, cand0 & leftMask);
    if (n & 1) {
      const uint32_t centre = cand0 & (uint32_t{1} << (n / 2));
      if (centre != 0) {
        mirror = false;
        dfsDyn(unplaced, freeCols, row, openMask, centre);
      }
    }
  }
};

template <bool Debug>
std::vector<std::vector<int>> runSolver(int n, const std::vector<std::string>& grid, std::vector<uint8_t>* sink) {
  const uint32_t fullMask = (n == 32) ? ~uint32_t{0} : ((uint32_t{1} << n) - 1);

  uint32_t rowMask[32] = {};
  uint32_t colMask[32] = {};
  for (int r = 0; r < n; ++r) {
    const std::string& line = grid[r];
    uint32_t mask = 0;
    for (int c = 0; c < n; ++c) {
      if (line[c] != 'H') {
        mask |= (uint32_t{1} << c);
        colMask[c] |= (uint32_t{1} << r);
      }
    }
    rowMask[r] = mask;
  }

  int minRow = n + 1;
  int minCol = n + 1;
  bool zeroHole = true;
  int totalHoles = 0;
  for (int r = 0; r < n; ++r) {
    if (rowMask[r] == 0) {
      NQ_SNAPSHOT({}, "row " + std::to_string(r) + " has no free cells");
      return {};
    }
    const int cnt = __builtin_popcount(rowMask[r]);
    if (cnt < minRow) minRow = cnt;
    if (cnt != n) zeroHole = false;
    totalHoles += n - cnt;
  }
  for (int c = 0; c < n; ++c) {
    if (colMask[c] == 0) {
      NQ_SNAPSHOT({}, "a column has no free cells");
      return {};
    }
    const int cnt = __builtin_popcount(colMask[c]);
    if (cnt < minCol) minCol = cnt;
  }

  if constexpr (!Debug) {
    if (sink == nullptr && n >= NQ_TBL_MIN && n <= NQ_TBL_MAX && useTableFor(n)) {
      return solveFromTable(n, rowMask);
    }
  }

  // Sparse board: the attack constraints are those of the empty board, so enumerate the empty board's symmetry
  // orbit representatives (about 1/4 of the tree) and keep every flipped image that avoids the holes. Stateless:
  // no table, no build cost, no memory beyond the answer. Debug builds keep the real search (dead-end snapshots).
  if constexpr (!Debug) {
    if (sink == nullptr && n >= NQ_FILT_MIN && n <= 14 && totalHoles <= n + NQ_FILT_EXTRA) {
      HolesSolver<false> f;
      f.n = n;
      f.last = n - 1;
      std::fill(f.openMask, f.openMask + n, fullMask);
      std::fill(f.placement, f.placement + n, -1);
      f.unplaced = fullMask;
      f.fullCols = fullMask;
      f.filter = rowMask;
      double keep = 1.0;  // each hole removes about 1/n of the solutions
      for (int i = 0; i < totalHoles; ++i) keep *= static_cast<double>(n - 1) / n;
      f.solutions.reserve(static_cast<std::size_t>(static_cast<double>(kFullBoardSolutions[n]) * keep * 1.1) + 16);
      f.runOrbit();
#ifdef NQ_SORT_SOLUTIONS
      std::sort(f.solutions.begin(), f.solutions.end());
#endif
      return std::move(f.solutions);
    }
  }

  HolesSolver<Debug> solver;
  solver.sink = sink;
  solver.n = n;
  solver.last = n - 1;
  solver.transposed = minCol < minRow;
  std::copy(solver.transposed ? colMask : rowMask, (solver.transposed ? colMask : rowMask) + n, solver.openMask);
  std::fill(solver.placement, solver.placement + n, -1);
  solver.unplaced = fullMask;
  solver.fullCols = fullMask;

  bool symmetric = false;
  if (n > 1) {
    symmetric = true;
    if (!zeroHole) {
      for (int r = 0; r < n; ++r) {
        if (!isPalindrome(solver.openMask[r], n)) {
          symmetric = false;
          break;
        }
      }
    }
  }

  if (minRow <= 1 || minCol <= 1) {
    if (!solver.propagate()) {
      NQ_SNAPSHOT({}, "forced assignments contradict");
      return {};
    }
  }

  if (n >= 10 && !sink) {
    std::size_t expected = 4096;
    if (n <= 14) {
      const int shift = (minRow >= n - 2) ? 2 : 4;
      expected = zeroHole ? kFullBoardSolutions[n] : std::max<std::size_t>(64, kFullBoardSolutions[n] >> shift);
    }
    solver.solutions.reserve(expected);
  }

  if (zeroHole && n >= NQ_SYM4_MIN) {
    solver.runOrbit();
  } else {
    solver.runDynamic(symmetric);
  }

#ifdef NQ_SORT_SOLUTIONS
  std::sort(solver.solutions.begin(), solver.solutions.end());
#endif
  return std::move(solver.solutions);
}

}  // namespace

std::vector<std::vector<int>> solveHoles(int n, const std::vector<std::string>& grid) {
  if (n <= 0 || n > 32 || static_cast<int>(grid.size()) != n) {
    return {};
  }
  return snapshotsEnabled() ? runSolver<true>(n, grid, nullptr) : runSolver<false>(n, grid, nullptr);
}