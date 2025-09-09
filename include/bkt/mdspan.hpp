#pragma once

#include <cuda/std/mdspan>
namespace bkt { namespace md = cuda::std; }

namespace bkt { 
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
//  namespace bkt { namespace md = std; }
//#elif __has_include(<experimental/mdspan>)
//  #include <experimental/mdspan>
//  namespace bkt { namespace md = std::experimental; }
//#else
//  #warning "mdspan not found; bkt::md alias unavailable"
//#endif
