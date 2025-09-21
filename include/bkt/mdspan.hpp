#pragma once
#include <cstddef>

#if defined(BKT_CUDA)
  #include <cuda/std/mdspan>
  namespace bkt { namespace md = ::cuda::std; }
#else
  #if __has_include(<mdspan/mdspan.hpp>)
    #include <mdspan/mdspan.hpp>
    namespace bkt { namespace md = ::Kokkos;}
  #else
    #include <experimental/mdspan>
    namespace bkt { namespace md = ::std; }
  #endif
#endif

namespace bkt {
  using index = std::size_t;
  constexpr index dyn = md::dynamic_extent;

  template<class T, class Extents,
           class Layout   = md::layout_right,
           class Accessor = md::default_accessor<T>>
  using mdspan_generic = md::mdspan<T, Extents, Layout, Accessor>;

  template<class T, index... Exts>
  using mdspan = mdspan_generic<T, md::extents<index, Exts...>>;

  template<index... Exts>
  using extents = md::extents<index, Exts...>;
}