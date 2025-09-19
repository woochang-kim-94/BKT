#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "bkt/common.hpp"
#include "bkt/constants.hpp"
#include "bkt/mdspan.hpp"

namespace bkt {
/**
 * @brief Class to generate Coulomb potential in G-space
 * @param gvecs_bohr G-vectors in units of 1/Bohr
 * @param qvec offset q-vector in units of 1/Bohr
 * @param vq0 Coulomb potential at G=0 in units of Hartree * Bohr^3
 * @param vqg output Coulomb potential in G-space in units of Hartree * Bohr^3
 * @note vqg should be preallocated with size (# of G-vectors)
 */
inline void vcoul(bkt::mdspan<const double, bkt::dyn, bkt::dyn> gvecs_bohr,
             const std::array<double, 3>& qvec,
             const double vq0,
             double* vqg) noexcept {
  
  double qg2 = 0.0;
  double qgx = 0.0;
  double qgy = 0.0;
  double qgz = 0.0;
  const size_t ng = gvecs_bohr.extent(0);
  // WK: need to parallelize this loop later
  // later we will adopt STL algorithm
  for (size_t ig = 0; ig < ng; ++ig) {
    qgx = gvecs_bohr(ig, 0) + qvec[0];
    qgy = gvecs_bohr(ig, 1) + qvec[1];
    qgz = gvecs_bohr(ig, 2) + qvec[2];
    qg2 = qgx * qgx + qgy * qgy + qgz * qgz;

    if (qg2 < bkt::phys::TOL6) [[unlikely]] {
      vqg[ig] = vq0; // G=0 case
    } else [[likely]] {
      vqg[ig] = 4.0 * bkt::phys::PI / qg2; // G!=0 case
    }
  }

}

} // namespace bkt
