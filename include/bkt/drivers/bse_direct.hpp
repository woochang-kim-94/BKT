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
 * @brief Compute the screened BSE direct kernel and write it to kd.bkt.h5
 *
 *   Kd(k1, k2; v, c, v', c') = 1/vol * sum_{G,G'} M_cc'(G) W(G,G') conj(M_vv'(G'))
 *
 * with the form factors of a pair of k-points, q = k1 - k2,
 *
 *   M_vv'(G) = <v,k1| e^{i(q+G).r} |v',k2>,   M_cc'(G) = <c,k1+Q| e^{i(q+G).r} |c',k2+Q>,
 *
 * and W split as (formalism 6.3)
 *
 *   W(G,G') = v(q+G) delta_{GG'}  +  [eps^-1(G,G') - delta_{GG'}] v(q+G'),
 *
 * in Hartree. The first term runs over the bare sphere
 * |G|^2 <= bare_coulomb_cutoff, the second only over the rows eps^-1 is
 * stored on, so W -> v beyond the screened cutoff with no separate branch.
 *
 * eps^-1 is stored at a q of its own zone, qtilde, and q = qtilde + Gumk:
 * the form factors carry e^{-i Gumk.r} so that their index is the stored one
 * (formalism 6.7). At finite Q the conduction pair carries
 * Gumk - (U1 - U2) instead (formalism 11.5).
 *
 * Writes the three regions of the (G,G') plane separately -- head
 * (G = G' = G_h, the G nearest the Coulomb divergence), wing (exactly one of
 * them G_h), body (neither) -- plus their sum. These are BKT's own regions:
 * BerkeleyGW factors the Coulomb out of its head and scales its wing by |q|
 * for untruncated runs, and converting between the two is the checker's job.
 *
 * Finished pairs are saved to kd.parts as the run goes and a rerun continues
 * from them.
 */
void run_bse_direct(const Config& cfg,
                    const Lattice& latt,
                    const Kpoints& kpts,
                    UnkrCache& unkr,
                    const PairGrid& grid,
                    const FiniteQMap& qmap,
                    int rank,
                    int size);

} // namespace bkt
