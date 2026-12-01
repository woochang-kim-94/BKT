#pragma once
#include "bkt/common.hpp"
#include "bkt/input.hpp"
#include "bkt/unkr_cache.hpp"
#include "bkt/lattice.hpp"
#include "bkt/wavevectors.hpp"

namespace bkt {

/**
 * @brief Compute the bare exchange (Fock) kernel Kexx and write it to kexx.bkt.h5
 *
 * Kexx(k, q, a, b, i, j) = dvol^2/vol * sum_G conj(M_aq,ik(G)) v(k-q+G) M_bq,jk(G)
 *
 * with M_nq,mk(G) = FFT_-[ sum_pol conj(u_nq(r)) u_mk(r) ] and dvol = vol/nfft.
 *
 * (k, q) pairs are distributed round-robin over MPI ranks; every rank holds the
 * full tensor and the result is combined with MPI_Reduce onto rank 0, which
 * writes the file.
 *
 * @param cfg               parsed input
 * @param latt              lattice
 * @param kpts              k-point grid
 * @param qpts              q-point grid (currently the same grid as kpts)
 * @param unkr              u_nk(r) on demand, backed by the resident u_nk(G)
 * @param rank              MPI rank
 * @param size              MPI communicator size
 */
void run_exchange_kernel(const Config& cfg,
                         const Lattice& latt,
                         const Kpoints& kpts,
                         const Kpoints& qpts,
                         UnkrCache& unkr,
                         int rank,
                         int size);

} // namespace bkt
