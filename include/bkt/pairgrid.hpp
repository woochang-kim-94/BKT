#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace bkt {

/**
 * @brief Two-dimensional decomposition of the (k1, k2) pair space over ranks.
 *
 * The pair loop is a disjoint partition: every (k1, k2) is computed by exactly
 * one rank, and the collective that follows sums each element against exact
 * zeros from every other rank. Nothing is accumulated across ranks, so ANY
 * partition produces bit-for-bit the same kernel. That is what makes this
 * change safe to make while the numbers are supposed to stay put.
 *
 * What it replaces is `for (pair = rank; pair < nk*nk; pair += size)`. That
 * round robin walks k1 through every value on every rank, so every rank needed
 * every wavefunction, and memory per rank did not fall when ranks were added.
 * Splitting the two axes over a pr x pc grid means a rank sees only
 *
 *     nk/pr  values of k1   and   nk/pc  values of k2,
 *
 * so its wavefunction footprint is ~ nk (1/pr + 1/pc), minimised at pr = pc,
 * where it is 2 nk / sqrt(P) -- it FALLS as ranks are added. The output tile
 * shrinks the same way, as (nk/pr)(nk/pc) = nk^2/P.
 *
 * pr is the divisor of `size` nearest sqrt(size), so pr*pc == size exactly and
 * no rank is left idle. A prime rank count degrades to pr = 1, which is the old
 * one-dimensional behaviour rather than an error.
 */
struct PairGrid {
  int pr{1}, pc{1};                 // process grid; pr*pc == size
  int ir{0}, ic{0};                 // this rank's coordinates
  std::vector<size_t> rows;         // the k1 this rank owns (contiguous)
  std::vector<size_t> cols;         // the k2 this rank owns (contiguous)
  std::vector<size_t> need;         // sorted union of rows and cols

  /// Position of global k in `need`, or need.size() if this rank does not hold it.
  size_t local_of(size_t ik) const {
    auto it = std::lower_bound(need.begin(), need.end(), ik);
    return (it != need.end() && *it == ik) ? size_t(it - need.begin()) : need.size();
  }
};

/// Balanced contiguous split of [0, n) into p parts; returns part i.
inline std::vector<size_t> block_of(size_t n, int p, int i) {
  const size_t q = n / size_t(p), r = n % size_t(p);
  const size_t beg = size_t(i) * q + std::min<size_t>(size_t(i), r);
  const size_t len = q + (size_t(i) < r ? 1 : 0);
  std::vector<size_t> v(len);
  for (size_t j = 0; j < len; ++j) v[j] = beg + j;
  return v;
}

/// Every k on every rank: what the drivers that are not pair-decomposed still want.
inline PairGrid make_full_grid(size_t nk) {
  PairGrid g;
  g.rows.resize(nk); g.cols.resize(nk);
  for (size_t i = 0; i < nk; ++i) g.rows[i] = g.cols[i] = i;
  g.need = g.rows;
  return g;
}

inline PairGrid make_pair_grid(size_t nk, int rank, int size) {
  PairGrid g;
  for (int d = 1; d * d <= size; ++d)
    if (size % d == 0) g.pr = d;          // largest divisor <= sqrt(size)
  g.pc = size / g.pr;
  // k1 is the slower axis, so give it the larger factor: consecutive ranks then
  // share a row block and read the same wavefunctions, which the file cache likes.
  if (g.pr < g.pc) std::swap(g.pr, g.pc);
  g.ir = rank / g.pc;
  g.ic = rank % g.pc;
  g.rows = block_of(nk, g.pr, g.ir);
  g.cols = block_of(nk, g.pc, g.ic);
  g.need = g.rows;
  g.need.insert(g.need.end(), g.cols.begin(), g.cols.end());
  std::sort(g.need.begin(), g.need.end());
  g.need.erase(std::unique(g.need.begin(), g.need.end()), g.need.end());
  return g;
}

} // namespace bkt
