#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <vector>
#include <array>
#include <algorithm>

// ---- configurable scalar types ----
using cplx = std::complex<double>;

#ifndef NUM_DIGITS
  #define NUM_DIGITS 8
#endif

// Functions shared by the CPU loops and the device functors carry BKT_HD.
#if defined(__CUDACC__)
  #define BKT_HD __host__ __device__
#else
  #define BKT_HD
#endif

#if defined(__GNUC__) || defined(__clang__)
    // This thing covers gcc, clang, nvc++ 
    #define RESTRICT __restrict__
#else
    #define RESTRICT
#endif
