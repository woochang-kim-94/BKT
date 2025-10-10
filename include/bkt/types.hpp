#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <vector>
#include <array>
#include <algorithm>

// ---- configurable scalar types ----
using cplx = std::complex<double>;

#ifndef AVX_ALIGN
  #define AVX_ALIGN 64   
#endif

#ifndef NUM_DIGITS
  #define NUM_DIGITS 8
#endif

#if defined(__GNUC__) || defined(__clang__)
    // This thing covers gcc, clang, nvc++ 
    #define RESTRICT __restrict__
#else
    #define RESTRICT
#endif

// ---- aligned allocator (POSIX) ----
#include <cstdlib>

namespace bkt {
template<typename T>
class AlignedAllocator {
public:
  static T* allocate(std::size_t n, std::size_t alignment = AVX_ALIGN) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, n * sizeof(T)) != 0) {
      throw std::bad_alloc();
    }
    T* typed_ptr = reinterpret_cast<T*>(ptr);
    std::fill(typed_ptr, typed_ptr + n, T{});
    return typed_ptr;
  }

  static void deallocate(T* ptr) {
    free(ptr);
  }
};
} // namespace bkt

