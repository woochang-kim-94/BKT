#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <vector>
#include <array>

// ---- configurable scalar types ----
namespace bkt {
  using index = std::size_t;        // for sizes/indices
  using iindex = std::ptrdiff_t;    // signed index
  using real = double;              // flip to float if needed
  using cplx = std::complex<real>;
}

#ifndef AVX_ALIGN
  #define AVX_ALIGN 64   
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
      return reinterpret_cast<T*>(ptr);
  }

  static void deallocate(T* ptr) {
    free(ptr);
  }
};
} // namespace bkt

