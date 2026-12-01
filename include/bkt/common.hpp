#pragma once

// STL
#include <cassert>
#include <algorithm>
#include <numeric>
#include <string>
#include <iostream>
#include "bkt/types.hpp"
#include "bkt/constants.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif



// Tiny helpers (header-only, inline)
namespace bkt {
  /**
   * @brief Threads for the FFT plans, taken from the OpenMP runtime.
   *
   * Deliberately not an input keyword. The environment already knows how many
   * cores the rank was given -- OMP_NUM_THREADS, or whatever srun's -c left
   * behind -- and a number in the input file could only ever disagree with it.
   */
  inline int omp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
  }

  template<class T>
  inline T sqr(T x) { return x * x; }

  inline int wrap_mod(int x, int n) {
    int r = x % n;
    return r < 0 ? r + n : r;
  }

  // quick clamp compatible with older compilers
  template<class T>
  inline T clamp(T v, T lo, T hi) {
    return std::min(hi, std::max(lo, v));
  }

}
