#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <vector>
#include <array>

// ---- configurable scalar types ----
namespace bt {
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

namespace bt {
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
} // namespace bt

#include <cuda/std/mdspan>
namespace bt { namespace md = cuda::std; }

namespace bt { 
  using index = std::size_t;
  constexpr index dyn = cuda::std::dynamic_extent;

  template<class T, class Extents,
           class Layout = cuda::std::layout_right,
           class Accessor = cuda::std::default_accessor<T>>
  using mdspan_generic = cuda::std::mdspan<T, Extents, Layout, Accessor>;

  template<class T, index... Exts>
  using mdspan = mdspan_generic<T, cuda::std::extents<index, Exts...>>;

  template<index... Exts>
  using extents = cuda::std::extents<index, Exts...>;
}
// TODO: check for mdspan availability
// ---- mdspan shim (C+ or experimental) ----
//#if __has_include(<cuda/std/mdspan>)
//#elif __has_include(<mdspan>)
//  #include <mdspan>
//  namespace bt { namespace md = std; }
//#elif __has_include(<experimental/mdspan>)
//  #include <experimental/mdspan>
//  namespace bt { namespace md = std::experimental; }
//#else
//  #warning "mdspan not found; bt::md alias unavailable"
//#endif
