#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include "bkt/constants.hpp"
#include "bkt/wavevectors.hpp"

namespace bkt {

/**
 * @brief The map k -> k + Q on the same k-list, with the umklapp that closes it.
 *
 * An exciton with centre-of-mass momentum Q is built from transitions that
 * take a valence state at one k to a conduction state at another, the two
 * differing by Q. BKT pairs the VALENCE state at k with the CONDUCTION state
 * at k + Q, so (conduction) - (valence) = Q with no negation
 * anywhere: the input `exciton_Q` is the physical exciton momentum and this
 * map receives it unchanged. This is the literature convention (Qiu, Cao,
 * Louie, PRL 115, 176801 (2015)) and deliberately NOT BerkeleyGW's, which
 * shifts the valence state by the NEGATIVE of the COM momentum. For
 * commensurate Q the two conventions are the same physics under a
 * k-relabeling; a comparison against bsemat.h5 must permute the k-axes by
 * k -> k + Q (both rows and columns). They genuinely diverge only on
 * incommensurate or patched grids.
 *
 * Both states must exist on the k-list already read, which is what makes this
 * arrangement cheap: one wavefunction file serves both sides. That requires Q
 * to be commensurate with the grid, and a k-point near the zone edge lands on
 * its partner only after a reciprocal-lattice shift, which is recorded in
 * \c umk and must be carried into the form factor exactly as the ordinary
 * umklapp of section 6.3 is.
 */
struct FiniteQMap {
  std::array<double,3> shift{};          // the shift applied, = +Q_exciton
  std::vector<size_t> idx;               // idx[ik]: where k_ik + Q sits in the list
  std::vector<std::array<int,3>> umk;    // k_ik + Q = k_{idx[ik]} + umk[ik]
  bool trivial{true};                    // Q = 0, so idx is the identity

  size_t operator[](size_t ik) const { return idx[ik]; }
};

/// Build the map, or throw naming the offending k-point.
inline FiniteQMap make_qmap(const Kpoints& kp, const std::array<double,3>& Q) {
  FiniteQMap m;
  m.shift = Q;
  m.trivial = std::abs(Q[0]) < bkt::phys::TOL6 &&
              std::abs(Q[1]) < bkt::phys::TOL6 &&
              std::abs(Q[2]) < bkt::phys::TOL6;
  m.idx.assign(kp.nk, 0);
  m.umk.assign(kp.nk, {0, 0, 0});
  if (m.trivial) {
    for (size_t ik = 0; ik < kp.nk; ++ik) m.idx[ik] = ik;
    return m;
  }
  for (size_t ik = 0; ik < kp.nk; ++ik) {
    const std::array<double,3> t{kp.crys[ik][0] + Q[0],
                                 kp.crys[ik][1] + Q[1],
                                 kp.crys[ik][2] + Q[2]};
    size_t hit = kp.nk;
    for (size_t jk = 0; jk < kp.nk && hit == kp.nk; ++jk) {
      std::array<double,3> d{};
      bool ok = true;
      for (int j = 0; j < 3 && ok; ++j) {
        d[size_t(j)] = t[size_t(j)] - kp.crys[jk][size_t(j)];
        if (std::abs(d[size_t(j)] - std::round(d[size_t(j)])) > bkt::phys::TOL6) ok = false;
      }
      if (ok) {
        hit = jk;
        for (int j = 0; j < 3; ++j) m.umk[ik][size_t(j)] = int(std::lround(d[size_t(j)]));
      }
    }
    if (hit == kp.nk) {
      auto s = [](double x) { return std::to_string(x); };
      throw std::runtime_error(
        "exciton_Q is not commensurate with the k-grid: k(" + std::to_string(ik) + ") = (" +
        s(kp.crys[ik][0]) + ", " + s(kp.crys[ik][1]) + ", " + s(kp.crys[ik][2]) +
        ") shifted by (" + s(Q[0]) + ", " + s(Q[1]) + ", " + s(Q[2]) +
        ") is not on the list, even modulo a reciprocal vector. Q must be a vector "
        "of the k-grid itself -- BerkeleyGW dies here too, with 'Finite momentum not "
        "commensurate with kgrid of WFN_co'.");
    }
    m.idx[ik] = hit;
  }
  return m;
}

} // namespace bkt
