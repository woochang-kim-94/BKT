#include "bkt/fft/fftw.hpp"
#include <algorithm>
#include <execution>
//#include "bkt/common.hpp"

namespace bkt::fft {
FFTDriver::FFTDriver(int nr1, int nr2, int nr3, int direction, int nthreads)
: _nr1(nr1), _nr2(nr2), _nr3(nr3), _direction(direction), _dist(nr1*nr2*nr3) {
  if (nthreads > 1) {
    fftw_init_threads();
    fftw_plan_with_nthreads(nthreads);
    _threads_inited = true;
  }

  // Use plan_many with howmany=1 so we can safely pass nullptr (ESTIMATE)
  int n[3]     = { _nr1, _nr2, _nr3 };
  int embed[3] = { _nr1, _nr2, _nr3 };

  // scratch buffer to plan
  fftw_complex* scratch_in  = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * _dist);

  _plan = fftw_plan_many_dft(
      /*rank*/3, n, /*howmany*/1,
      /*in*/  scratch_in, embed, /*istride*/1, /*idist*/_dist,
      /*out*/ scratch_in, embed, /*ostride*/1, /*odist*/_dist,
      /*direction*/ _direction, FFTW_PATIENT);
  fftw_free(scratch_in);
}

FFTDriver::~FFTDriver() {
  if (_plan) fftw_destroy_plan(_plan);
  if (_threads_inited) fftw_cleanup_threads();
}

void FFTDriver::exec(cplx* data_in, cplx* data_out, double scale) const {
  fftw_execute_dft(_plan,
      reinterpret_cast<fftw_complex*>(data_in),
      reinterpret_cast<fftw_complex*>(data_out));

  //const size_t total = static_cast<std::size_t>(_dist);
  //std::transform(/*std::execution::par_unseq,*/ // WK: conflict with nvc++ 
  //               data_out, data_out + total, data_out,
  //               [scale](auto z){ return z * scale; });
}


BatchFFTDriver::BatchFFTDriver(int nbnd, int nr1, int nr2, int nr3,
   int direction, int nthreads)
: _nbnd(nbnd), _nr1(nr1), _nr2(nr2), _nr3(nr3), _direction(direction), _dist(nr1*nr2*nr3) {
  if (nthreads > 1) { 
    fftw_init_threads();
    fftw_plan_with_nthreads(nthreads); 
    _threads_inited = true; 
  }
  int n[3]     = {_nr1, _nr2, _nr3}; 
  int embed[3] = {_nr1, _nr2, _nr3}; // physical dimensions of the output array. without padding it is the same as n
  // we assume input and output have the same layout

  // scratch buffer to plan
  //fftw_complex* scratch_in  = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * _dist * _nbnd);


  _plan = fftw_plan_many_dft(3, n, _nbnd,
                             /*in*/  nullptr, embed, /*istride*/1, /*idist*/_dist,
                             /*out*/ nullptr, embed, /*ostride*/1, /*odist*/_dist,
                             _direction, FFTW_ESTIMATE);
  //fftw_free(scratch_in);
}

BatchFFTDriver::~BatchFFTDriver() {
  if (_plan) fftw_destroy_plan(_plan);
  if (_threads_inited) fftw_cleanup_threads();
}

void BatchFFTDriver::exec(cplx* data_in, cplx* data_out, const double scale) const {
  fftw_execute_dft(_plan,
    reinterpret_cast<fftw_complex*>(data_in),
    reinterpret_cast<fftw_complex*>(data_out));
  const size_t total = size_t(_nbnd * _nr1 * _nr2 * _nr3);

  // WK: scale the output. later we add an parallel version if needed
  //std::transform(/*std::execution::par_unseq,*/ // WK: conflict with nvc++
  //               data_out, data_out + total, data_out, [scale](auto z){ return z * scale; });
}


void put_FFTbox(
  bkt::mdspan<int, bkt::dyn, bkt::dyn> gvecs,   
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> unkg,
  size_t nbnd, size_t ng,
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> fftbox)  
{
  size_t nr1 = fftbox.extent(1);
  size_t nr2 = fftbox.extent(2);
  size_t nr3 = fftbox.extent(3);

  auto wrap_index = [](int g, size_t N) {
      int m = g % static_cast<int>(N); // now m is in (-N+1, N-1)
      if (m < 0) m += static_cast<int>(N); // now m is in (0, N-1)
      return static_cast<size_t>(m);
  };

  // WK: Later need to add omp parallel 
  for (size_t ibnd = 0; ibnd < nbnd; ++ibnd) {
      for (size_t ig = 0; ig < ng; ++ig) {
          auto h = gvecs(ig, 0);
          auto k = gvecs(ig, 1);
          auto l = gvecs(ig, 2);
          auto ix = wrap_index(h, nr1);
          auto iy = wrap_index(k, nr2);
          auto iz = wrap_index(l, nr3);
          fftbox(ibnd, ix, iy, iz) = unkg(ibnd, ig);  // or += if accumulate
      }
  }
}

} // namespace bkt::fft