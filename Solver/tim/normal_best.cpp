// Normal case:
// - N = 4..9:  zero-table 32-bit bitmask backtracking with D4 symmetry pruning (< 0.7 KB stack, instant setup).
// - N = 10..12: specialized template<int N> SWAR bit-parallel solver (3 x uint64_t, four 16-bit lanes/word,
//   DONE = 0x7000) with forward checking, row-singleton & column hidden-single unit propagation (H >= 3),
//   center-out lane order, lazy dual-axis MRV2, direct rem==1/rem==2 resolution, and disjoint D4 symmetry partition.
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "nqueens.h"

namespace {

int solutionCount(int n) {
  constexpr int counts[13] = {1, 1, 0, 0, 2, 10, 4, 40, 92, 352, 724, 2680, 14200};
  return (n >= 0 && n <= 12) ? counts[n] : 0;
}

// ---- Ultra-light zero-table 32-bit bitmask solver for small boards N = 4..9 ----
struct SmallBit32 {
  int n;
  int mid;
  std::uint32_t allowed[10];
  int cols[10];
  int orbit[8][10];
  std::vector<std::vector<int>>* out;

  bool lessThan(const int* a, const int* b) const {
    for (int r = 0; r < n; ++r)
      if (a[r] != b[r]) return a[r] < b[r];
    return false;
  }

  bool same(const int* a, const int* b) const {
    for (int r = 0; r < n; ++r)
      if (a[r] != b[r]) return false;
    return true;
  }

  bool visited(const int* v) const {
    const int first = v[0];
    if (first > mid) return false;
    const int lowest = n - 1 - first;
    const int last = v[n - 1];
    if (last < first || last > lowest) return false;
    int r0 = -1, rl = -1;
    for (int r = 0; r < n; ++r) {
      if (v[r] == 0) r0 = r;
      if (v[r] == n - 1) rl = r;
    }
    return r0 >= first && r0 <= lowest && rl >= first && rl <= lowest;
  }

  void emit() {
    int inv[10];
    const int m = n - 1;
    for (int r = 0; r < n; ++r) inv[cols[r]] = r;
    for (int r = 0; r < n; ++r) {
      const int bot = m - r;
      orbit[0][r] = cols[r];
      orbit[1][r] = m - cols[r];
      orbit[2][r] = cols[bot];
      orbit[3][r] = m - cols[bot];
      orbit[4][r] = inv[r];
      orbit[5][r] = m - inv[r];
      orbit[6][r] = inv[bot];
      orbit[7][r] = m - inv[bot];
    }
    const int first = cols[0];
    const int lowest = m - first;
    if (cols[m] > first && cols[m] < lowest && inv[0] > first && inv[0] < lowest && inv[m] > first && inv[m] < lowest) {
      for (int i = 0; i < 8; ++i) out->emplace_back(orbit[i], orbit[i] + n);
      return;
    }
    int smallest = 0;
    for (int i = 1; i < 8; ++i)
      if (visited(orbit[i]) && lessThan(orbit[i], orbit[smallest])) smallest = i;
    if (smallest != 0) return;
    for (int i = 0; i < 8; ++i) {
      bool seen = false;
      for (int j = 0; j < i && !seen; ++j) seen = same(orbit[i], orbit[j]);
      if (!seen) out->emplace_back(orbit[i], orbit[i] + n);
    }
  }

  void place(int row, std::uint32_t usedCols, std::uint32_t d1, std::uint32_t d2) {
    if (row >= n) {
      emit();
      return;
    }
    if (row + 1 == n) {
      std::uint32_t f = allowed[row] & ~(usedCols | d1 | d2);
      while (f) {
        const std::uint32_t b = f & (~f + 1);
        f ^= b;
        cols[row] = __builtin_ctz(b);
        emit();
      }
      return;
    }
    std::uint32_t f1 = allowed[row] & ~(usedCols | d1 | d2);
    const std::uint32_t al2 = allowed[row + 1];
    while (f1) {
      const std::uint32_t b1 = f1 & (~f1 + 1);
      f1 ^= b1;
      const std::uint32_t c2 = usedCols | b1;
      const std::uint32_t d12 = (d1 | b1) << 1;
      const std::uint32_t d22 = (d2 | b1) >> 1;
      std::uint32_t f2 = al2 & ~(c2 | d12 | d22);
      if (!f2) continue;
      cols[row] = __builtin_ctz(b1);
      do {
        const std::uint32_t b2 = f2 & (~f2 + 1);
        f2 ^= b2;
        cols[row + 1] = __builtin_ctz(b2);
        place(row + 2, c2 | b2, (d12 | b2) << 1, (d22 | b2) >> 1);
      } while (f2);
    }
  }

  __attribute__((noinline)) void run(int size) {
    n = size;
    mid = (n - 1) / 2;
    const std::uint32_t full = (std::uint32_t{1} << n) - 1u;
    const std::uint32_t edges = std::uint32_t{1} | (std::uint32_t{1} << (n - 1));
    for (int col = 0; col <= mid; ++col) {
      const int lowest = n - 1 - col;
      const std::uint32_t band = ((std::uint32_t{1} << (lowest + 1)) - 1u) & ~((std::uint32_t{1} << col) - 1u);
      for (int r = 0; r < n; ++r) allowed[r] = (r < col || r > lowest) ? (full & ~edges) : full;
      allowed[n - 1] &= band;
      cols[0] = col;
      const std::uint32_t bit = std::uint32_t{1} << col;
      place(1, bit, bit << 1, bit >> 1);
    }
  }
};

// ---- Specialized SWAR solver for N = 10, 11, 12 ----
template <int N>
struct SwarSolver {
  static constexpr int M = N - 1;
  static constexpr int MID = M / 2;
  static constexpr bool IS_EVEN = (N % 2 == 0);
  static constexpr std::uint64_t ONES = 0x0001000100010001ULL;
  static constexpr std::uint64_t HIGH = 0x8000800080008000ULL;
  static constexpr std::uint64_t DONE = 0x7000ULL;
  static constexpr std::uint32_t FULL = (std::uint32_t{1} << N) - 1u;
  static constexpr int STRIDE = 16;

  static constexpr std::uint32_t ringMask(int lo, int hi) {
    std::uint32_t mask = 0;
    for (int c = lo; c <= hi; ++c)
      if (c >= 0 && c < N) mask |= (std::uint32_t{1} << c);
    return mask;
  }
  static constexpr std::uint32_t CENTER_RING1 = ringMask(MID - 1, (N / 2) + 1);
  static constexpr std::uint32_t CENTER_RING2 = ringMask(MID - 3, (N / 2) + 3) & ~CENTER_RING1;

  struct Atk {
    std::uint64_t m0, m1, m2;
  };

  int l2r[12];
  int r2l[12];
  Atk atk[N * STRIDE];
  int cols[12];
  std::vector<std::vector<int>>* out;
  bool fast8;

  void initAtk() {
    // Center-out lane order (slight bottom bias): central rows constrain the most diagonals, minimizing MRV branches.
    int idx = 0;
    const int center = N / 2;
    l2r[idx++] = center;
    for (int d = 1; idx < N; ++d) {
      if (center + d < N) l2r[idx++] = center + d;
      if (center - d >= 0) l2r[idx++] = center - d;
    }
    for (int i = N; i < 12; ++i) l2r[i] = i;
    for (int i = 0; i < N; ++i) r2l[l2r[i]] = i;

    for (int li = 0; li < N; ++li) {
      const int r = l2r[li];
      for (int c = 0; c < N; ++c) {
        std::uint64_t m[3] = {0, 0, 0};
        for (int lii = 0; lii < N; ++lii) {
          std::uint64_t keep;
          if (lii == li) {
            keep = DONE;
          } else {
            const int rr = l2r[lii];
            std::uint64_t bad = std::uint64_t{1} << c;
            const int dr = rr > r ? rr - r : r - rr;
            if (c + dr < N) bad |= std::uint64_t{1} << (c + dr);
            if (c - dr >= 0) bad |= std::uint64_t{1} << (c - dr);
            keep = (std::uint64_t{FULL} & ~bad) | DONE;
          }
          m[lii >> 2] |= keep << ((lii & 3) * 16);
        }
        for (int lii = N; lii < 12; ++lii) m[lii >> 2] |= DONE << ((lii & 3) * 16);
        atk[li * STRIDE + c] = {m[0], m[1], m[2]};
      }
    }
  }

  static inline bool anyDead(std::uint64_t b0, std::uint64_t b1, std::uint64_t b2) {
    return (((((b0 - ONES) & ~b0) | ((b1 - ONES) & ~b1) | ((b2 - ONES) & ~b2)) & HIGH) != 0);
  }

  static bool lessThan(const int* a, const int* b) {
    for (int r = 0; r < N; ++r)
      if (a[r] != b[r]) return a[r] < b[r];
    return false;
  }

  static bool same(const int* a, const int* b) {
    for (int r = 0; r < N; ++r)
      if (a[r] != b[r]) return false;
    return true;
  }

  static bool visited2c(const int* v, int col) {
    if (v[0] != col) return false;
    const int lo = M - col;
    if (v[M] != lo) return false;
    int r0 = -1, rl = -1;
    for (int r = 0; r < N; ++r) {
      if (v[r] == 0) r0 = r;
      if (v[r] == M) rl = r;
    }
    return r0 >= col && r0 <= lo && rl >= col && rl <= lo && (r0 + rl <= M);
  }

  __attribute__((noinline)) void emit() {
    int inv[N];
    for (int r = 0; r < N; ++r) inv[cols[r]] = r;
    int orbit[8][N];
    for (int r = 0; r < N; ++r) {
      const int bot = M - r;
      orbit[0][r] = cols[r];
      orbit[1][r] = M - cols[r];
      orbit[2][r] = cols[bot];
      orbit[3][r] = M - cols[bot];
      orbit[4][r] = inv[r];
      orbit[5][r] = M - inv[r];
      orbit[6][r] = inv[bot];
      orbit[7][r] = M - inv[bot];
    }
    auto& o = *out;
    if (fast8) {
      for (int i = 0; i < 8; ++i) o.emplace_back(orbit[i], orbit[i] + N);
      return;
    }
    const int col = cols[0];
    int smallest = 0;
    for (int i = 1; i < 8; ++i)
      if (visited2c(orbit[i], col) && lessThan(orbit[i], orbit[smallest])) smallest = i;
    if (smallest != 0) return;
    for (int i = 0; i < 8; ++i) {
      bool seen = false;
      for (int j = 0; j < i && !seen; ++j) seen = same(orbit[i], orbit[j]);
      if (!seen) o.emplace_back(orbit[i], orbit[i] + N);
    }
  }

  inline void solveRem1(std::uint64_t b0, std::uint64_t b1, std::uint64_t b2) {
    const std::uint64_t a0 = ~(b0 << 1) & HIGH;
    const std::uint64_t a1 = ~(b1 << 1) & HIGH;
    int li, c;
    if (a0) {
      const int sh = __builtin_ctzll(a0) - 15;
      li = sh >> 4;
      c = __builtin_ctz(static_cast<std::uint32_t>(b0 >> sh));
    } else if (a1) {
      const int sh = __builtin_ctzll(a1) - 15;
      li = 4 + (sh >> 4);
      c = __builtin_ctz(static_cast<std::uint32_t>(b1 >> sh));
    } else {
      const int sh = __builtin_ctzll(~(b2 << 1) & HIGH) - 15;
      li = 8 + (sh >> 4);
      c = __builtin_ctz(static_cast<std::uint32_t>(b2 >> sh));
    }
    cols[l2r[li]] = c;
    emit();
  }

  inline void solveRem2(std::uint64_t b0, std::uint64_t b1, std::uint64_t b2, std::uint32_t needCols) {
    const std::uint64_t s0 = b0 & (b0 - ONES), s1 = b1 & (b1 - ONES), s2 = b2 & (b2 - ONES);
    const std::uint64_t u0 = ((s0 - ONES) & ~s0) & HIGH;
    const std::uint64_t u1 = ((s1 - ONES) & ~s1) & HIGH;
    const std::uint64_t u2 = ((s2 - ONES) & ~s2) & HIGH;
    if (u0 | u1 | u2) {
      if (u0) {
        const int sh = __builtin_ctzll(u0) - 15;
        const int c = __builtin_ctz(static_cast<std::uint32_t>(b0 >> sh));
        cols[l2r[sh >> 4]] = c;
        const Atk& a = atk[sh + c];
        b0 = (b0 & a.m0) | (DONE << sh);
        b1 &= a.m1;
        b2 &= a.m2;
      } else if (u1) {
        const int sh = __builtin_ctzll(u1) - 15;
        const int c = __builtin_ctz(static_cast<std::uint32_t>(b1 >> sh));
        cols[l2r[4 + (sh >> 4)]] = c;
        const Atk& a = atk[64 + sh + c];
        b0 &= a.m0;
        b1 = (b1 & a.m1) | (DONE << sh);
        b2 &= a.m2;
      } else {
        const int sh = __builtin_ctzll(u2) - 15;
        const int c = __builtin_ctz(static_cast<std::uint32_t>(b2 >> sh));
        cols[l2r[8 + (sh >> 4)]] = c;
        const Atk& a = atk[128 + sh + c];
        b0 &= a.m0;
        b1 &= a.m1;
        b2 = (b2 & a.m2) | (DONE << sh);
      }
      if (!anyDead(b0, b1, b2)) solveRem1(b0, b1, b2);
      return;
    }
    std::uint64_t a0 = ~(b0 << 1) & HIGH;
    std::uint64_t a1 = ~(b1 << 1) & HIGH;
    std::uint64_t a2 = ~(b2 << 1) & HIGH;
    int liA, liB;
    if (a0) {
      const std::uint64_t b = a0 & (~a0 + 1);
      a0 ^= b;
      liA = __builtin_ctzll(b) >> 4;
      liB = a0 ? (__builtin_ctzll(a0) >> 4)
               : (a1 ? 4 + (__builtin_ctzll(a1) >> 4) : 8 + (__builtin_ctzll(a2) >> 4));
    } else if (a1) {
      const std::uint64_t b = a1 & (~a1 + 1);
      a1 ^= b;
      liA = 4 + (__builtin_ctzll(b) >> 4);
      liB = a1 ? 4 + (__builtin_ctzll(a1) >> 4) : 8 + (__builtin_ctzll(a2) >> 4);
    } else {
      const std::uint64_t b = a2 & (~a2 + 1);
      a2 ^= b;
      liA = 8 + (__builtin_ctzll(b) >> 4);
      liB = 8 + (__builtin_ctzll(a2) >> 4);
    }
    const int rA = l2r[liA], rB = l2r[liB];
    const int dr = rA > rB ? rA - rB : rB - rA;
    const std::uint32_t cb1 = needCols & (~needCols + 1);
    const int cA = __builtin_ctz(cb1);
    const int cB = __builtin_ctz(needCols ^ cb1);
    if (dr != cB - cA) {
      cols[rA] = cA;
      cols[rB] = cB;
      emit();
      cols[rA] = cB;
      cols[rB] = cA;
      emit();
    }
  }

  void dfs(std::uint64_t b0, std::uint64_t b1, std::uint64_t b2, std::uint32_t needCols, int rem) {
    for (;;) {
      std::uint64_t s0, s1, s2;
      for (;;) {
        if (rem == 2) {
          solveRem2(b0, b1, b2, needCols);
          return;
        }
        if (rem == 1) {
          solveRem1(b0, b1, b2);
          return;
        }

        // Row singleton propagation
        s0 = b0 & (b0 - ONES);
        s1 = b1 & (b1 - ONES);
        s2 = b2 & (b2 - ONES);
        const std::uint64_t u0 = ((s0 - ONES) & ~s0) & HIGH;
        const std::uint64_t u1 = ((s1 - ONES) & ~s1) & HIGH;
        const std::uint64_t u2 = ((s2 - ONES) & ~s2) & HIGH;
        if (u0 | u1 | u2) {
          int c;
          if (u0) {
            const int sh = __builtin_ctzll(u0) - 15;
            c = __builtin_ctz(static_cast<std::uint32_t>(b0 >> sh));
            cols[l2r[sh >> 4]] = c;
            const Atk& a = atk[sh + c];
            b0 = (b0 & a.m0) | (DONE << sh);
            b1 &= a.m1;
            b2 &= a.m2;
          } else if (u1) {
            const int sh = __builtin_ctzll(u1) - 15;
            c = __builtin_ctz(static_cast<std::uint32_t>(b1 >> sh));
            cols[l2r[4 + (sh >> 4)]] = c;
            const Atk& a = atk[64 + sh + c];
            b0 &= a.m0;
            b1 = (b1 & a.m1) | (DONE << sh);
            b2 &= a.m2;
          } else {
            const int sh = __builtin_ctzll(u2) - 15;
            c = __builtin_ctz(static_cast<std::uint32_t>(b2 >> sh));
            cols[l2r[8 + (sh >> 4)]] = c;
            const Atk& a = atk[128 + sh + c];
            b0 &= a.m0;
            b1 &= a.m1;
            b2 = (b2 & a.m2) | (DONE << sh);
          }
          if (anyDead(b0, b1, b2)) return;
          needCols ^= (std::uint32_t{1} << c);
          --rem;
          continue;
        }

        // SWAR column dead check + hidden-single column propagation (for all rem >= 3)
        {
          std::uint64_t once = b0 ^ b1 ^ b2;
          std::uint64_t twice = (b0 & b1) | (b2 & (b0 | b1));
          const std::uint64_t o1 = once >> 32, t1 = twice >> 32;
          twice = twice | t1 | (once & o1);
          once ^= o1;
          const std::uint64_t o2 = once >> 16, t2 = twice >> 16;
          twice = twice | t2 | (once & o2);
          once ^= o2;
          if ((static_cast<std::uint32_t>(once | twice) & needCols) != needCols) return;
          const std::uint32_t hid = static_cast<std::uint32_t>(once & ~twice) & needCols;
          if (hid) {
            const std::uint32_t cbit = hid & (~hid + 1);
            const int c = __builtin_ctz(cbit);
            const std::uint64_t cmask = ONES << c;
            if (const std::uint64_t h0 = b0 & cmask) {
              const int sh = __builtin_ctzll(h0) & ~15;
              cols[l2r[sh >> 4]] = c;
              const Atk& a = atk[sh + c];
              b0 = (b0 & a.m0) | (DONE << sh);
              b1 &= a.m1;
              b2 &= a.m2;
            } else if (const std::uint64_t h1 = b1 & cmask) {
              const int sh = __builtin_ctzll(h1) & ~15;
              cols[l2r[4 + (sh >> 4)]] = c;
              const Atk& a = atk[64 + sh + c];
              b0 &= a.m0;
              b1 = (b1 & a.m1) | (DONE << sh);
              b2 &= a.m2;
            } else {
              const int sh = __builtin_ctzll(b2 & cmask) & ~15;
              cols[l2r[8 + (sh >> 4)]] = c;
              const Atk& a = atk[128 + sh + c];
              b0 &= a.m0;
              b1 &= a.m1;
              b2 = (b2 & a.m2) | (DONE << sh);
            }
            if (anyDead(b0, b1, b2)) return;
            needCols ^= cbit;
            --rem;
            continue;
          }
        }
        break;
      }

      // 2-bit row MRV fast path with tail-loop on the second child
      const std::uint64_t t0 = s0 & (s0 - ONES);
      const std::uint64_t t1 = s1 & (s1 - ONES);
      const std::uint64_t t2 = s2 & (s2 - ONES);
      const std::uint64_t p0 = ((t0 - ONES) & ~t0) & HIGH;
      const std::uint64_t p1 = ((t1 - ONES) & ~t1) & HIGH;
      const std::uint64_t p2 = ((t2 - ONES) & ~t2) & HIGH;

      if (p0 | p1 | p2) {
        int baseCell, br;
        std::uint32_t m;
        std::uint64_t d0 = 0, d1 = 0, d2 = 0;
        if (p0) {
          const int sh = __builtin_ctzll(p0) - 15;
          baseCell = sh;
          br = l2r[sh >> 4];
          m = static_cast<std::uint32_t>(b0 >> sh) & 0xfffu;
          d0 = DONE << sh;
        } else if (p1) {
          const int sh = __builtin_ctzll(p1) - 15;
          baseCell = 64 + sh;
          br = l2r[4 + (sh >> 4)];
          m = static_cast<std::uint32_t>(b1 >> sh) & 0xfffu;
          d1 = DONE << sh;
        } else {
          const int sh = __builtin_ctzll(p2) - 15;
          baseCell = 128 + sh;
          br = l2r[8 + (sh >> 4)];
          m = static_cast<std::uint32_t>(b2 >> sh) & 0xfffu;
          d2 = DONE << sh;
        }

        const std::uint32_t bitA = m & (~m + 1);
        const std::uint32_t bitB = m ^ bitA;
        const int cA = __builtin_ctz(bitA);
        const int cB = __builtin_ctz(bitB);

        const Atk& aA = atk[baseCell + cA];
        const std::uint64_t nb0 = (b0 & aA.m0) | d0;
        const std::uint64_t nb1 = (b1 & aA.m1) | d1;
        const std::uint64_t nb2 = (b2 & aA.m2) | d2;
        if (!anyDead(nb0, nb1, nb2)) {
          cols[br] = cA;
          if (rem == 3) solveRem2(nb0, nb1, nb2, needCols ^ bitA);
          else dfs(nb0, nb1, nb2, needCols ^ bitA, rem - 1);
        }

        const Atk& aB = atk[baseCell + cB];
        b0 = (b0 & aB.m0) | d0;
        b1 = (b1 & aB.m1) | d1;
        b2 = (b2 & aB.m2) | d2;
        if (anyDead(b0, b1, b2)) return;
        cols[br] = cB;
        needCols ^= bitB;
        --rem;
        continue;
      }

      // Lazy dual-axis MRV2 (2-row column, center-first) with tail-loop on the second child
      {
        std::uint64_t one = b0 ^ b1 ^ b2;
        std::uint64_t two = (b0 & b1) | (b2 & (b0 | b1));
        std::uint64_t thr = b0 & b1 & b2;
        const std::uint64_t o1 = one >> 32, t1_ = two >> 32, h1 = thr >> 32;
        thr = thr | h1 | (two & (o1 | t1_)) | (one & t1_);
        two = two | t1_ | (one & o1);
        one ^= o1;
        const std::uint64_t o2 = one >> 16, t2_ = two >> 16, h2 = thr >> 16;
        thr = thr | h2 | (two & (o2 | t2_)) | (one & t2_);
        two = two | t2_ | (one & o2);
        const std::uint32_t colPair = static_cast<std::uint32_t>(two & ~thr) & needCols;
        if (colPair) {
          const std::uint32_t pick = (colPair & CENTER_RING1)
                                         ? (colPair & CENTER_RING1)
                                         : ((colPair & CENTER_RING2) ? (colPair & CENTER_RING2) : colPair);
          const std::uint32_t cbit = pick & (~pick + 1);
          const int c = __builtin_ctz(cbit);
          const std::uint64_t cmask = ONES << c;
          std::uint64_t h0 = b0 & cmask, h1_ = b1 & cmask, h2_ = b2 & cmask;
          int lA, lB;
          if (h0) {
            const std::uint64_t hb = h0 & (~h0 + 1);
            h0 ^= hb;
            lA = __builtin_ctzll(hb) >> 4;
            lB = h0 ? (__builtin_ctzll(h0) >> 4)
                    : (h1_ ? 4 + (__builtin_ctzll(h1_) >> 4) : 8 + (__builtin_ctzll(h2_) >> 4));
          } else if (h1_) {
            const std::uint64_t hb = h1_ & (~h1_ + 1);
            h1_ ^= hb;
            lA = 4 + (__builtin_ctzll(hb) >> 4);
            lB = h1_ ? 4 + (__builtin_ctzll(h1_) >> 4) : 8 + (__builtin_ctzll(h2_) >> 4);
          } else {
            const std::uint64_t hb = h2_ & (~h2_ + 1);
            h2_ ^= hb;
            lA = 8 + (__builtin_ctzll(hb) >> 4);
            lB = 8 + (__builtin_ctzll(h2_) >> 4);
          }
          {
            const Atk& a = atk[lA * STRIDE + c];
            const std::uint64_t nb0 = (b0 & a.m0) | (lA < 4 ? (DONE << (lA * 16)) : 0);
            const std::uint64_t nb1 = (b1 & a.m1) | ((lA >= 4 && lA < 8) ? (DONE << ((lA - 4) * 16)) : 0);
            const std::uint64_t nb2 = (b2 & a.m2) | (lA >= 8 ? (DONE << ((lA - 8) * 16)) : 0);
            if (!anyDead(nb0, nb1, nb2)) {
              cols[l2r[lA]] = c;
              dfs(nb0, nb1, nb2, needCols ^ cbit, rem - 1);
            }
          }
          const Atk& a = atk[lB * STRIDE + c];
          b0 = (b0 & a.m0) | (lB < 4 ? (DONE << (lB * 16)) : 0);
          b1 = (b1 & a.m1) | ((lB >= 4 && lB < 8) ? (DONE << ((lB - 4) * 16)) : 0);
          b2 = (b2 & a.m2) | (lB >= 8 ? (DONE << ((lB - 8) * 16)) : 0);
          if (anyDead(b0, b1, b2)) return;
          cols[l2r[lB]] = c;
          needCols ^= cbit;
          --rem;
          continue;
        }
      }

      // 3-bit, then 4-bit, then first active row (center-out order) with tail-loop on last child
      const std::uint64_t a0 = ~(b0 << 1) & HIGH;
      const std::uint64_t a1 = ~(b1 << 1) & HIGH;
      const std::uint64_t a2 = ~(b2 << 1) & HIGH;
      const std::uint64_t q0 = t0 & (t0 - ONES), q1 = t1 & (t1 - ONES), q2 = t2 & (t2 - ONES);
      std::uint64_t x0 = ((q0 - ONES) & ~q0) & a0;
      std::uint64_t x1 = ((q1 - ONES) & ~q1) & a1;
      std::uint64_t x2 = ((q2 - ONES) & ~q2) & a2;
      if (!(x0 | x1 | x2)) {
        const std::uint64_t v0 = q0 & (q0 - ONES), v1 = q1 & (q1 - ONES), v2 = q2 & (q2 - ONES);
        x0 = ((v0 - ONES) & ~v0) & a0;
        x1 = ((v1 - ONES) & ~v1) & a1;
        x2 = ((v2 - ONES) & ~v2) & a2;
        if (!(x0 | x1 | x2)) {
          x0 = a0;
          x1 = a1;
          x2 = a2;
        }
      }

      int baseCell, br;
      std::uint32_t bestMask;
      std::uint64_t d0 = 0, d1 = 0, d2 = 0;
      if (x0) {
        const int sh = __builtin_ctzll(x0) - 15;
        baseCell = sh;
        br = l2r[sh >> 4];
        bestMask = static_cast<std::uint32_t>(b0 >> sh) & 0xfffu;
        d0 = DONE << sh;
      } else if (x1) {
        const int sh = __builtin_ctzll(x1) - 15;
        baseCell = 64 + sh;
        br = l2r[4 + (sh >> 4)];
        bestMask = static_cast<std::uint32_t>(b1 >> sh) & 0xfffu;
        d1 = DONE << sh;
      } else {
        const int sh = __builtin_ctzll(x2) - 15;
        baseCell = 128 + sh;
        br = l2r[8 + (sh >> 4)];
        bestMask = static_cast<std::uint32_t>(b2 >> sh) & 0xfffu;
        d2 = DONE << sh;
      }

      for (;;) {
        const std::uint32_t bit = bestMask & (~bestMask + 1);
        bestMask ^= bit;
        const int c = __builtin_ctz(bit);
        const Atk& a = atk[baseCell + c];
        if (!bestMask) {
          b0 = (b0 & a.m0) | d0;
          b1 = (b1 & a.m1) | d1;
          b2 = (b2 & a.m2) | d2;
          if (anyDead(b0, b1, b2)) return;
          cols[br] = c;
          needCols ^= bit;
          --rem;
          break;
        }
        const std::uint64_t nb0 = (b0 & a.m0) | d0;
        const std::uint64_t nb1 = (b1 & a.m1) | d1;
        const std::uint64_t nb2 = (b2 & a.m2) | d2;
        if (!anyDead(nb0, nb1, nb2)) {
          cols[br] = c;
          dfs(nb0, nb1, nb2, needCols ^ bit, rem - 1);
        }
      }
    }
  }

  __attribute__((noinline)) void run() {
    initAtk();
    const std::uint32_t edges = std::uint32_t{1} | (std::uint32_t{1} << M);
    auto makeBoard = [&](const std::uint32_t* alByRow) {
      std::uint64_t b[3] = {0, 0, 0};
      for (int li = 0; li < N; ++li) b[li >> 2] |= std::uint64_t{alByRow[l2r[li]]} << ((li & 3) * 16);
      for (int li = N; li < 12; ++li) b[li >> 2] |= DONE << ((li & 3) * 16);
      return std::array<std::uint64_t, 3>{b[0], b[1], b[2]};
    };
    auto applyQueen = [&](std::array<std::uint64_t, 3>& b, int r, int c) {
      const int li = r2l[r];
      const Atk& a = atk[li * STRIDE + c];
      b[0] &= a.m0;
      b[1] &= a.m1;
      b[2] &= a.m2;
      b[li >> 2] |= DONE << ((li & 3) * 16);
    };

    // 1. Corner case: (0, 0) + (1, c1), c1 in [2, M-1], with transpose cut (col 1 strictly below row c1).
    fast8 = true;
    cols[0] = 0;
    for (int c1 = 2; c1 <= M - 1; ++c1) {
      cols[1] = c1;
      std::uint32_t al[12];
      al[0] = DONE;
      al[1] = DONE;
      for (int r = 2; r < N; ++r) al[r] = (r <= c1) ? (FULL & ~std::uint32_t{2}) : FULL;
      auto b = makeBoard(al);
      applyQueen(b, 0, 0);
      applyQueen(b, 1, c1);
      if (!anyDead(b[0], b[1], b[2]))
        dfs(b[0], b[1], b[2], FULL & ~(std::uint32_t{1} | (std::uint32_t{1} << c1)), N - 2);
    }

    // 2. Non-corner disjoint 3-part partition for col in [1, strictMaxCol].
    constexpr int strictMaxCol = IS_EVEN ? MID : (MID - 1);
    for (int col = 1; col <= strictMaxCol; ++col) {
      const int lo = M - col;
      const std::uint32_t bandFull = ((std::uint32_t{1} << (lo + 1)) - 1u) & ~((std::uint32_t{1} << col) - 1u);
      const std::uint32_t bandStrict = bandFull & ~(std::uint32_t{1} << lo);

      fast8 = true;
      if (col + 1 < lo) {
        std::uint32_t al[12];
        al[0] = DONE;
        for (int r = 1; r < N; ++r) al[r] = (r < col || r > lo) ? (FULL & ~edges) : FULL;
        al[lo] &= ~std::uint32_t{1};
        al[col] &= ~(std::uint32_t{1} << M);
        al[M] &= bandStrict;
        auto b = makeBoard(al);
        cols[0] = col;
        applyQueen(b, 0, col);
        if (!anyDead(b[0], b[1], b[2]))
          dfs(b[0], b[1], b[2], FULL & ~(std::uint32_t{1} << col), N - 1);
      }

      if (col + 1 < lo) {
        std::uint32_t al[12];
        al[0] = DONE;
        for (int r = 1; r < N; ++r) al[r] = (r < col || r > lo) ? (FULL & ~edges) : FULL;
        al[col] &= ~(std::uint32_t{1} << M);
        al[M] &= bandStrict;
        al[lo] = DONE;
        auto b = makeBoard(al);
        cols[0] = col;
        cols[lo] = 0;
        applyQueen(b, 0, col);
        applyQueen(b, lo, 0);
        if (!anyDead(b[0], b[1], b[2]))
          dfs(b[0], b[1], b[2], FULL & ~((std::uint32_t{1} << col) | std::uint32_t{1}), N - 2);
      }

      fast8 = false;
      for (int rL = col + 1; rL <= lo; ++rL) {
        std::uint32_t al[12];
        al[0] = DONE;
        for (int r = 1; r < M; ++r) {
          al[r] = (r < col || r > lo) ? (FULL & ~edges) : FULL;
          if (r > M - rL) al[r] &= ~(std::uint32_t{1} << M);
        }
        al[M] = DONE;
        al[rL] = DONE;
        auto b = makeBoard(al);
        cols[0] = col;
        cols[M] = lo;
        cols[rL] = 0;
        applyQueen(b, 0, col);
        applyQueen(b, M, lo);
        applyQueen(b, rL, 0);
        if (!anyDead(b[0], b[1], b[2]))
          dfs(b[0], b[1], b[2], FULL & ~((std::uint32_t{1} << col) | (std::uint32_t{1} << lo) | std::uint32_t{1}), N - 3);
      }
    }
  }
};

template <int N>
void runSwar(std::vector<std::vector<int>>& solutions) {
  SwarSolver<N> solver;
  solver.out = &solutions;
  solver.run();
}

}  // namespace

std::vector<std::vector<int>> solveNQueens(int n) {
  std::vector<std::vector<int>> solutions;
  if (n < 1) return solutions;
  if (n == 1) {
    solutions.push_back({0});
    return solutions;
  }
  if (n < 4 || n > 12) return solutions;
  solutions.reserve(static_cast<std::size_t>(solutionCount(n)));
  switch (n) {
    case 12: runSwar<12>(solutions); break;
    case 11: runSwar<11>(solutions); break;
    case 10: runSwar<10>(solutions); break;
    default: {
      SmallBit32 solver;
      solver.out = &solutions;
      solver.run(n);
      break;
    }
  }
  return solutions;
}
