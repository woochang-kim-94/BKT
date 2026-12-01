#include "bkt/fft/fftw.hpp"

namespace bkt::fft {

void put_FFTbox(
  bkt::mdspan<int, bkt::dyn, bkt::dyn> gvecs,   
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn> unkg,
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> fftbox)  
{
  const size_t nbnd = unkg.extent(0);
  const size_t npol = unkg.extent(1);
  const size_t ng   = unkg.extent(2);
  size_t nr1 = fftbox.extent(2);
  size_t nr2 = fftbox.extent(3);
  size_t nr3 = fftbox.extent(4);

  auto wrap_index = [](int g, size_t N) {
      int m = g % static_cast<int>(N); // now m is in (-N+1, N-1)
      if (m < 0) m += static_cast<int>(N); // now m is in (0, N-1)
      return static_cast<size_t>(m);
  };

  // WK: Later need to add omp parallel 
  for (size_t ibnd = 0; ibnd < nbnd; ++ibnd) {
    // Both spinor components live on the same G-sphere, so gvecs is reused.
    for (size_t ipol = 0; ipol < npol; ++ipol) {
      for (size_t ig = 0; ig < ng; ++ig) {
          auto h = gvecs(ig, 0);
          auto k = gvecs(ig, 1);
          auto l = gvecs(ig, 2);
          auto ix = wrap_index(h, nr1);
          auto iy = wrap_index(k, nr2);
          auto iz = wrap_index(l, nr3);
          fftbox(ibnd, ipol, ix, iy, iz) = unkg(ibnd, ipol, ig);  // or += if accumulate
      }
    }
  }
}

} // namespace bkt::fft
