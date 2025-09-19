#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "bkt/common.hpp"
#include "bkt/constants.hpp"
#include "bkt/lattice.hpp"
#include "bkt/mdspan.hpp"

namespace bkt {
/**
 * @brief Class to represent k-points in the Brillouin zone
 */
struct Kpoints {
  bkt::Lattice lattice{}; // Lattice object containing the lattice vectors
  size_t nk{}; // number of k-points
  std::vector<std::array<double,3>> crys{}; // in crystal  
  std::vector<std::array<double,3>> bohr{}; // in Bohr^-1

  /**
   * @brief Construct Kpoints from crystal coordinates and Lattice and convert to Bohr^-1.
   * The inputs are all small data that can be passed by value.
   * @param lattice Lattice object containing the lattice vectors
   * @param _crys nk x 3 array of k-points in crystal (fractional) coordinates
   */
  Kpoints(std::vector<std::array<double, 3>> _crys, bkt::Lattice _lattice, size_t _nk) {
    lattice = _lattice;
    nk = _nk;
    crys = _crys;
    bohr.resize(nk);

    // Convert to Bohr^-1 using the reciprocal lattice vectors
    for (size_t ik = 0; ik < nk; ++ik) {
      bohr[ik][0] = crys[ik][0]*lattice.bvec[0][0] + crys[ik][1]*lattice.bvec[1][0] + crys[ik][2]*lattice.bvec[2][0];
      bohr[ik][1] = crys[ik][0]*lattice.bvec[0][1] + crys[ik][1]*lattice.bvec[1][1] + crys[ik][2]*lattice.bvec[2][1];
      bohr[ik][2] = crys[ik][0]*lattice.bvec[0][2] + crys[ik][1]*lattice.bvec[1][2] + crys[ik][2]*lattice.bvec[2][2];
    }
  }
};


struct Gvectors {
  public:
  bkt::Lattice lattice{}; // Lattice object containing the lattice vectors
  std::array<size_t,3> FFTgrid{}; // nr1, nr2, nr3
  size_t ng{}; // number of G-vectors. Note ng does not need to be equal to nr1*nr2*nr3
  
  private: 
  std::vector<int> _hkls{}; // zero frequency centered Miller indices of G-vectors. Size: ng x 3
  std::vector<double> _bohr{}; // G-vectors in Bohr^-1. Size: ng x 3

  public:

  Gvectors() = default;

  Gvectors(bkt::Lattice _lattice) {
    lattice = _lattice;
  }

  /**
   * @brief Construct Gvectors from Lattice and FFT grid size.
   * The inputs are all small data that can be passed by value.
   * @param lattice Lattice object containing the lattice vectors
   * @param _FFTgrid 3-element array of FFT grid size in each direction
   */
  Gvectors(bkt::Lattice _lattice, std::array<size_t,3> _FFTgrid) {
    lattice = _lattice;
    FFTgrid = _FFTgrid;
    ng = FFTgrid[0] * FFTgrid[1] * FFTgrid[2];
    // construct hkls and bohr
    _hkls.resize(ng * 3);
    _bohr.resize(ng * 3);
    // hkls
    fill_hkls();
    // bohr
    fill_bohr();
  }

  auto hkls() noexcept {
    return bkt::mdspan<int, bkt::dyn, bkt::dyn>(_hkls.data(), ng, 3);
  }
  auto hkls() const noexcept {
    return bkt::mdspan<const int, bkt::dyn, bkt::dyn>(_hkls.data(), ng, 3);
  }
  auto bohr() noexcept {
    return bkt::mdspan<double, bkt::dyn, bkt::dyn>(_bohr.data(), ng, 3);
  }
  auto bohr() const noexcept {
    return bkt::mdspan<const double, bkt::dyn, bkt::dyn>(_bohr.data(), ng, 3);
  }
  auto hkls_data() noexcept {
    return _hkls.data();
  }
  auto hkls_data() const noexcept {
    return _hkls.data();
  }
  auto bohr_data() noexcept {
    return _bohr.data();
  }
  auto bohr_data() const noexcept {
    return _bohr.data();
  }

  /**
   * @brief Get the gvector in Bohr^-1 given Miller indices (h,k,l)
   * @note (h, k, l) is zero frequency centered
   */
  std::array<double, 3> bohr_at(int h, int k, int l) const {
    auto gvecs_bohr = bohr(); 
    size_t ig = locate_ig(h, k, l);
    return {gvecs_bohr(ig, 0), gvecs_bohr(ig, 1), gvecs_bohr(ig, 2)};
  }



  void fill_hkls() noexcept {
    size_t nr1 = FFTgrid[0], nr2 = FFTgrid[1], nr3 = FFTgrid[2];
    auto gvecs_hkls = hkls();
    
    std::size_t ig = 0;
    for (std::size_t _h = 0; _h < nr1; ++_h) {
      const int h = fft_signed(static_cast<int>(_h), static_cast<int>(nr1));
      for (std::size_t _k = 0; _k < nr2; ++_k) {
        const int k = fft_signed(static_cast<int>(_k), static_cast<int>(nr2));
        for (std::size_t _l = 0; _l < nr3; ++_l) {
          const int l = fft_signed(static_cast<int>(_l), static_cast<int>(nr3));
          gvecs_hkls(ig, 0) = h;
          gvecs_hkls(ig, 1) = k;
          gvecs_hkls(ig, 2) = l;
          ++ig; // row-major: l fastest, then k, then h
        }
      }
    }
  }

  int fft_signed(int i, int N) noexcept {
    const int half = N / 2;                 // if N is even, half = N/2; if N is odd, half = (N-1)/2
    // we adopt the positive Nyquist convention -- keep the +N/2 index for even N
    if (i <= half) return i;            
    else return i - N;                 
  }

  void fill_bohr() noexcept {
    // WK: parallelize this loop later
    auto gvecs_bohr = bohr();
    auto gvecs_hkls = hkls();
    for (size_t ig = 0; ig < ng; ++ig) {
      int h = gvecs_hkls(ig, 0);
      int k = gvecs_hkls(ig, 1);
      int l = gvecs_hkls(ig, 2);
      gvecs_bohr(ig, 0) = h * lattice.bvec[0][0] + k * lattice.bvec[1][0] + l * lattice.bvec[2][0];
      gvecs_bohr(ig, 1) = h * lattice.bvec[0][1] + k * lattice.bvec[1][1] + l * lattice.bvec[2][1];
      gvecs_bohr(ig, 2) = h * lattice.bvec[0][2] + k * lattice.bvec[1][2] + l * lattice.bvec[2][2];
    }
  }
  /**
   * @brief Locate the index of a G-vector given Miller indices (h,k,l)
   * @note (h, k, l) is zero frequency centered
   * @throw std::out_of_range if the G-vector is not found
   */  
  size_t locate_ig(size_t h, size_t k, size_t l) const {
    //WK: In principle we construct a hash table for faster lookup
    // but it will cost extra memory so we don't do that for now
    auto gvecs_hkls = hkls();
    for (size_t ig = 0; ig < ng; ++ig) {
      if (gvecs_hkls(ig, 0) == h && gvecs_hkls(ig, 1) == k && gvecs_hkls(ig, 2) == l) {
        return ig;
      }
    }
    throw std::out_of_range("Gvector::locate_ig: G-vector not found");
  }
};

} // namespace bkt
