#pragma once
#include "bkt/common.hpp"
#include "bkt/input.hpp"
#include "bkt/unkr_cache.hpp"
#include "bkt/lattice.hpp"
#include "bkt/wavevectors.hpp"
#include "bkt/pairgrid.hpp"
#include "bkt/finiteq.hpp"

namespace bkt {

/**
 * @brief Compute the BSE exchange kernel and write it to kx.bkt.h5
 *
 *   Kx(k1, k2; v, c, v', c') = 1/vol * sum_G conj(M_vc(k1,G)) vbar(G) M_v'c'(k2,G)
 *
 * with the form factor of a transition at one k-point,
 *
 *   M_vc(k, G) = <v,k| e^{-i(Q+G).r} |c,k+Q> = FFT_-[ sum_pol conj(u^pol_vk) u^pol_c,k+Q e^{-i G0.r} ],
 *
 * Q the exciton momentum (valence at k, conduction at k+Q) and
 * vbar(G) = v(Q+G) the bare Coulomb interaction, in Hartree. At Q = 0 the
 * head vbar(G=0) is zero. The conduction state is stored at the k-point
 * idx(k) of the grid with k+Q = k_idx + U, so G0 = +U (formalism 11.3);
 * at Q = 0, G0 = 0.
 *
 * Each form factor depends on ONE k-point. Two residencies follow, chosen
 * by the planner (vc_tile):
 *
 *  - resident: M_vc(k, G) is built once for every (k, v, c) and kept, and
 *    the (k1, k2) loop performs no transforms: nk*nv*nc in all.
 *  - tiled: when that does not fit. For each k1 a store of its form factors
 *    is held while those of every k2 pass through in tiles, rebuilt as they
 *    are needed.
 *
 * Both give the same kernel bit for bit. Finished pairs are saved to
 * kx.parts as the run goes and a rerun continues from them.
 */
void run_bse_exchange(const Config& cfg,
                      const Lattice& latt,
                      const Kpoints& kpts,
                      UnkrCache& unkr,
                      const PairGrid& grid,
                      const FiniteQMap& qmap,
                      int rank,
                      int size);

} // namespace bkt
