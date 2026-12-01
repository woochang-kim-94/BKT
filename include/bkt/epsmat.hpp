#pragma once
#include <array>
#include <string>
#include <vector>
#include "bkt/common.hpp"

namespace bkt {

/**
 * @brief Inverse dielectric matrices read from BerkeleyGW epsmat.h5 / eps0mat.h5
 *
 * Holds eps^-1(G, G'; q) for every q on the grid, together with the map from
 * the epsilon G-ordering onto offsets in BKT's FFT box.
 *
 * Three details about the file format are easy to get wrong and are handled
 * here once:
 *
 *  1. `mats/matrix` is stored TRANSPOSED relative to a naive C-order read.
 *     write_matrix.f90:697 writes data(1,ii,...) = matrix(ii,jj) at
 *     offset(3) = jj-1, so Fortran dim 2 is the row and dim 3 the column; the
 *     Fortran HDF5 API reverses dimensions, so the file's axis 3 is the column
 *     and axis 4 the row. Getting this backwards still yields a Hermitian-
 *     looking W of the right magnitude, so it is silent.
 *  2. The file mixes two index spaces. `gind_eps2rho` and `vcoul` are indexed
 *     by the epsilon index; `gind_rho2eps` and `ekin` by the RHO index.
 *  3. eps^-1 is UNSYMMETRISED (matrix_type = 0), so v attaches to the COLUMN:
 *     W(G,G') = eps^-1(G,G') v(q+G').
 */
struct EpsMat {
  size_t nq{};                                  // total q, including q0
  size_t nmtx_max{};                            // max matrix dimension over q
  double ecuts{};                               // screened Coulomb cutoff, Ry
  int    icutv{};                               // truncation flag used by Epsilon

  std::vector<size_t> nmtx;                     // (nq) matrix dimension per q
  std::vector<std::array<double,3>> qpts;       // (nq) crystal coords; q0 stored as (0,0,0)
  std::vector<char> is_q0;                      // (nq) 1 if this entry came from eps0mat.h5

  /** (nq, nmtx_max, nmtx_max) row-major: eps_inv[(iq*nmtx_max + ig)*nmtx_max + igp] */
  std::vector<cplx> eps_inv;
  /**
   * (nq, nmtx_max) epsilon index -> flat FFT-box offset, valid only when the
   * umklapp vector G0 vanishes. Diagnostics use it; the direct-term driver
   * must shift by G0 and therefore uses g_miller below.
   */
  std::vector<size_t> g_eps2fft;
  /**
   * (nq, nmtx_max, 3) Miller indices of each epsilon G, relative to the stored
   * (folded) q. For a pair with momentum transfer q = qtilde + G0, the
   * form factor index is G = m - G0, so the FFT offset must be built per pair.
   */
  std::vector<int> g_miller;

  const cplx* eps(size_t iq) const { return eps_inv.data() + iq * nmtx_max * nmtx_max; }
  const size_t* gmap(size_t iq) const { return g_eps2fft.data() + iq * nmtx_max; }
  const int* miller(size_t iq) const { return g_miller.data() + iq * nmtx_max * 3; }

  /**
   * @brief Index of the stored q matching qc (crystal), modulo a reciprocal vector.
   * @return index into qpts, or nq if not found.
   */
  size_t find_q(const std::array<double,3>& qc) const;
};

/**
 * @brief Read epsmat.h5 and eps0mat.h5 into a single EpsMat.
 *
 * Runs a self-check of the whole index chain before returning: |q+G|^2 is
 * reconstructed from gind_eps2rho -> components -> bdot and compared against
 * the file's own stored vcoul (= 8 pi / |q+G|^2 in Ry). That exercises the
 * 1-based conversion, the RHO indirection and the Miller lookup with no physics
 * involved, so a mapping error is caught before it can masquerade as a
 * disagreement in the kernel.
 *
 * @param eps_path   epsmat.h5 (finite q)
 * @param eps0_path  eps0mat.h5 (the shifted q0); pass "" to skip
 * @param FFTgrid    BKT's FFT box; must match the file's mf_header FFTgrid
 * @param verbose    print the header summary and check results
 */
EpsMat read_epsmat(const std::string& eps_path,
                   const std::string& eps0_path,
                   const std::array<size_t,3>& FFTgrid,
                   bool verbose = true);

} // namespace bkt
