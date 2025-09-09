#pragma once

// STL
#include <cassert>
#include <algorithm>
#include <numeric>
#include <string>
#include <iostream>

// Project headers
#include "types.hpp"
#include "constants.hpp"



// Tiny helpers (header-only, inline)
namespace bkt {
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
