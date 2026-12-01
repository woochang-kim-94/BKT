#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "bkt/common.hpp"
#include "bkt/constants.hpp"
#include "bkt/mdspan.hpp"
#include <string>

namespace bkt {

/**
 * @brief Coulomb truncation scheme. Values match BerkeleyGW's `icutv`
 *        (Common/nrtype.f90) so the two can be compared without a lookup table.
 */
enum class Trunc : int { none = 0, slab = 6 };

inline Trunc trunc_from(const std::string& s) {
  if (s == "none") return Trunc::none;
  if (s == "slab") return Trunc::slab;
  throw std::runtime_error("truncation must be \"none\" or \"slab\", got: " + s);
}

/**
 * @brief Half the slab height, in Bohr, with the geometry checked.
 *
 * BerkeleyGW uses `zc = pi/sqrt(bdot_33)`, which for a cell with a3 along the
 * slab normal is |a3|/2. The truncated form below splits q+G into in-plane and
 * out-of-plane parts using Cartesian components, and that is only the same
 * split BerkeleyGW makes when a3 is orthogonal to a1 and a2 -- true for any
 * sensible slab cell, but silently wrong if it is not, so it is checked.
 */
inline double slab_zc(const std::array<std::array<double,3>,3>& avec) {
  auto dot=[](const std::array<double,3>& u, const std::array<double,3>& v){
    return u[0]*v[0]+u[1]*v[1]+u[2]*v[2]; };
  const double n3 = std::sqrt(dot(avec[2],avec[2]));
  for (int i = 0; i < 2; ++i) {
    const double ni = std::sqrt(dot(avec[i],avec[i]));
    if (std::abs(dot(avec[i],avec[2])) > 1e-8 * ni * n3)
      throw std::runtime_error("slab truncation needs a3 orthogonal to a1 and a2; "
        "the in-plane / out-of-plane split is taken from Cartesian components.");
  }
  return 0.5 * n3;
}

/**
 * @brief Class to generate Coulomb potential in G-space
 * @param gvecs_bohr G-vectors in units of 1/Bohr
 * @param qvec offset q-vector in units of 1/Bohr
 * @param vq0 Coulomb potential at G=0 in units of Hartree * Bohr^3
 * @param vqg output Coulomb potential in G-space in units of Hartree * Bohr^3
 * @param trunc truncation scheme; Trunc::none reproduces the bare 4 pi / |q+G|^2
 * @param zc half the slab height in Bohr, from slab_zc(); ignored unless slab
 * @note vqg should be preallocated with size (# of G-vectors)
 *
 * Slab truncation cuts the interaction beyond +-zc along the normal:
 *
 *     v(q+G) = (4 pi / |q+G|^2) [ 1 - exp(-|k_xy| zc) cos(k_z zc) ]
 *
 * matching vcoul_generator.f90:786 up to the Rydberg/Hartree factor of two.
 * In two dimensions this changes v from 1/q^2 to 1/q as q -> 0, which is not a
 * detail: it is what makes the q = 0 average finite, what makes the unsymmetrised
 * wing vanish on its own (see q0_wing in input.hpp), and what sets two-dimensional
 * exciton binding energies.
 */
/**
 * @brief v(q+G) for one G, the per-element formula shared by the CPU loop
 *        (vcoul, vcoul_box) and the device transform. Units: Hartree * Bohr^3.
 */
struct VcoulAt {
  double qx, qy, qz;   // q in Bohr^-1
  double vq0;          // value at q+G = 0
  bool   slab;         // slab truncation
  double zc;           // half slab height, Bohr
  bool   q_zero;       // q == 0 exactly, so ig == 0 is the head
  BKT_HD double operator()(double gx, double gy, double gz, size_t ig) const {
    const double qgx = gx + qx, qgy = gy + qy, qgz = gz + qz;
    const double qg2 = qgx * qgx + qgy * qgy + qgz * qgz;
    if ((q_zero && ig == 0) || qg2 < 1.0E-12) return vq0;   // the q + G = 0 head (TOL12)
    double v = 4.0 * 3.141592653589793238462643383279502884 / qg2;
    if (slab) {
      const double kxy = sqrt(qgx * qgx + qgy * qgy);
      const double kz  = fabs(qgz);
      v *= 1.0 - exp(-kxy * zc) * cos(kz * zc);
    }
    return v;
  }
};

inline void vcoul(bkt::mdspan<const double, bkt::dyn, bkt::dyn> gvecs_bohr,
             const std::array<double, 3>& qvec,
             const double vq0,
             double* vqg,
             Trunc trunc = Trunc::none,
             double zc = 0.0) noexcept {
  
  // The q+G = 0 element is an IDENTITY, not a magnitude. It occurs only when the
  // momentum transfer is exactly zero and G = 0, and both are exact in floating
  // point: k1 - k2 for the same k-point subtracts to 0.0, G0 is integer, and
  // Miller (0,0,0) gives exactly zero. Testing "is this small" instead was safe
  // only while vq0 = 0. Once vq0 carries the Brillouin-zone average of v, a false
  // positive substitutes a number 5-35x the local v for a legitimate element --
  // large, smooth and entirely plausible. The margin was thin too: |B| for a
  // 30x30 supercell is 1/30 of the unit-cell vector, so a 30x30 k-grid on it puts
  // the smallest legitimate |q+G|^2 at 1.7e-6, barely above TOL6, and a 60x60
  // grid below it. TOL12 below is a guard against a bug, not the mechanism.
  const bool q_zero = (qvec[0] == 0.0 && qvec[1] == 0.0 && qvec[2] == 0.0);
  const VcoulAt v_at{qvec[0], qvec[1], qvec[2], vq0, trunc == Trunc::slab, zc, q_zero};
  const size_t ng = gvecs_bohr.extent(0);
  for (size_t ig = 0; ig < ng; ++ig)
    vqg[ig] = v_at(gvecs_bohr(ig, 0), gvecs_bohr(ig, 1), gvecs_bohr(ig, 2), ig);
}

} // namespace bkt
