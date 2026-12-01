#pragma once
#include <mpi.h>
#include <algorithm>
#include <vector>
#include "bkt/types.hpp"
#include "bkt/pairgrid.hpp"

namespace bkt {

/**
 * @brief Place one rank's (rows x cols) tile of kernel elements into the full
 *        (nk, nk) kernel, nvc2 = nv*nc*nv*nc elements per (k1, k2).
 */
inline void place_kernel_tile(const PairGrid& gs, const cplx* tile, cplx* full,
                              size_t nk, size_t nvc2)
{
  for (size_t a = 0; a < gs.rows.size(); ++a)
    for (size_t b = 0; b < gs.cols.size(); ++b)
      std::copy_n(tile + (a*gs.cols.size() + b)*nvc2, nvc2,
                  full + (gs.rows[a]*nk + gs.cols[b])*nvc2);
}

/**
 * @brief Collect the per-rank kernel tiles into the full (nk, nk, nvc2)
 *        kernel on rank 0. Every (k1, k2) has exactly one owner, so tiles are
 *        placed, not summed. `full` must hold nk*nk*nvc2 elements on rank 0
 *        and is unused elsewhere.
 */
inline void collect_kernel_tiles(const cplx* tile, size_t ntile, cplx* full,
                                 const PairGrid& grid, size_t nk, size_t nvc2,
                                 int rank, int size)
{
  if (rank != 0) {
    MPI_Send(tile, int(ntile*2), MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    return;
  }
  place_kernel_tile(grid, tile, full, nk, nvc2);
  size_t nbuf = 0;
  for (int src = 1; src < size; ++src) {
    const PairGrid gs = make_pair_grid(nk, src, size);
    nbuf = std::max(nbuf, gs.rows.size()*gs.cols.size()*nvc2);
  }
  std::vector<cplx> buf(nbuf);
  for (int src = 1; src < size; ++src) {
    const PairGrid gs = make_pair_grid(nk, src, size);
    const size_t n = gs.rows.size()*gs.cols.size()*nvc2;
    MPI_Recv(buf.data(), int(n*2), MPI_DOUBLE, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    place_kernel_tile(gs, buf.data(), full, nk, nvc2);
  }
}

} // namespace bkt
