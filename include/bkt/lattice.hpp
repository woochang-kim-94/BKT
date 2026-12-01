#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "bkt/common.hpp"
#include "bkt/constants.hpp"

namespace bkt {
/// Struct representing lattice vectors and derived quantities.
///
/// Direct lattice vectors (avec) are given in Bohr.
/// Reciprocal lattice vectors (bvec) are computed automatically.
struct Lattice {
  std::array<std::array<double,3>,3> avec{};  // direct lattice vectors (Bohr)
  std::array<std::array<double,3>,3> bvec{};  // reciprocal lattice vectors (Bohr^-1)
  double vol     = 0.0;
  double rec_vol = 0.0;
  double alat    = 0.0;
  double c       = 0.0;

  /**
   * Construct a Lattice from direct lattice vectors.
   *
   * @param A_bohr 3x3 array of lattice vectors in Bohr, which read from input parser.
   */
  Lattice() = default;
  explicit Lattice(const std::array<std::array<double,3>,3>& avec_in) {
    avec = avec_in;

    const auto a1 = avec[0], a2 = avec[1], a3 = avec[2];
    const auto a2xa3 = cross(a2, a3);
    const auto a3xa1 = cross(a3, a1);
    const auto a1xa2 = cross(a1, a2);

    vol = dot(a1, a2xa3);
    if (std::abs(vol) <= 0.0)
      throw std::runtime_error("Lattice volume is zero (degenerate cell).");

    const double f = 2.0 * bkt::phys::PI / vol;
    set(bvec[0], scale(a2xa3, f));
    set(bvec[1], scale(a3xa1, f));
    set(bvec[2], scale(a1xa2, f));

    rec_vol = dot(bvec[0], cross(bvec[1], bvec[2]));
    alat = norm(a1);
    c    = norm(a3);
  }

private:
  static inline void set(std::array<double,3>& dst, const std::array<double,3>& src) {
    dst[0]=src[0]; dst[1]=src[1]; dst[2]=src[2];
  }
  static inline std::array<double,3> cross(const std::array<double,3>& u,
                                           const std::array<double,3>& v) {
    return { u[1]*v[2] - u[2]*v[1],
             u[2]*v[0] - u[0]*v[2],
             u[0]*v[1] - u[1]*v[0] };
  }
  static inline double dot(const std::array<double,3>& u,
                           const std::array<double,3>& v) {
    return u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
  }
  static inline double norm(const std::array<double,3>& u) {
    return std::sqrt(dot(u,u));
  }
  static inline std::array<double,3> scale(const std::array<double,3>& u, double s) {
    return { s*u[0], s*u[1], s*u[2] };
  }
};

} // namespace bkt
