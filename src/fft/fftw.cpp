#include "bkt/fft/fftw.hpp"
#include <new>
#include <algorithm>
#include <execution>
//#include "bkt/common.hpp"

namespace bkt::fft {
FFTDriver::FFTDriver(int nr1, int nr2, int nr3, int direction, int nthreads, unsigned flags)
: nr1_(nr1), nr2_(nr2), nr3_(nr3), direction_(direction), dist_(nr1*nr2*nr3) {
  if (nthreads > 1) {
    fftw_init_threads();
    fftw_plan_with_nthreads(nthreads);
    threads_inited_ = true;
  }

  // Use plan_many with howmany=1 so we can safely pass nullptr (ESTIMATE)
  int n[3]     = { nr1_, nr2_, nr3_ };
  int embed[3] = { nr1_, nr2_, nr3_ };

  // scratch buffer to plan
  fftw_complex* scratch_in  = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * dist_);

  plan_ = fftw_plan_many_dft(
      /*rank*/3, n, /*howmany*/1,
      /*in*/  scratch_in, embed, /*istride*/1, /*idist*/dist_,
      /*out*/ scratch_in, embed, /*ostride*/1, /*odist*/dist_,
  // FFTW_UNALIGNED is required, not optional. exec() calls fftw_execute_dft with
  // whatever pointer the caller has -- typically a slice at offset i*nfft into a
  // form-factor array -- while the plan was built on an fftw_malloc'd buffer. If
  // nfft*sizeof(cplx) is not a multiple of the SIMD width those alignments
  // differ, FFTW dispatches a vectorised codelet on an underaligned pointer, and
  // the process dies. nfft = 45*45*135 does exactly this (16 mod 32); a grid
  // like 25*25*192 happens not to, which is why this went unnoticed.
      /*direction*/ direction_, flags);
  fftw_free(scratch_in);
}

FFTDriver::~FFTDriver() {
  if (plan_) fftw_destroy_plan(plan_);
  if (threads_inited_) fftw_cleanup_threads();
}

void FFTDriver::exec(cplx* data_in, cplx* data_out, double scale) const {
  fftw_execute_dft(plan_,
      reinterpret_cast<fftw_complex*>(data_in),
      reinterpret_cast<fftw_complex*>(data_out));

  //const size_t total = static_cast<std::size_t>(dist_);
  //std::transform(/*std::execution::par_unseq,*/ // WK: conflict with nvc++ 
  //               data_out, data_out + total, data_out,
  //               [scale](auto z){ return z * scale; });
}


BatchFFTDriver::BatchFFTDriver(int nbatch, int nr1, int nr2, int nr3,
   int direction, int nthreads, unsigned flags)
: nbatch_(nbatch), nr1_(nr1), nr2_(nr2), nr3_(nr3), direction_(direction), dist_(nr1*nr2*nr3) {
  if (nthreads > 1) { 
    fftw_init_threads();
    fftw_plan_with_nthreads(nthreads); 
    threads_inited_ = true; 
  }
  int n[3]     = {nr1_, nr2_, nr3_}; 
  int embed[3] = {nr1_, nr2_, nr3_}; // physical dimensions of the output array. without padding it is the same as n
  // we assume input and output have the same layout

  // A real scratch buffer, sized for the whole batch. Passing nullptr here is
  // only legal under FFTW_ESTIMATE, which never touches the arrays; MEASURE and
  // PATIENT time actual transforms and dereference them, so nullptr segfaults
  // during planning. The buffer must be dist_ * nbatch_, not dist_ -- the plan
  // strides over the whole batch.
  fftw_complex* scratch = (fftw_complex*) fftw_malloc(
      sizeof(fftw_complex) * size_t(dist_) * size_t(nbatch_));
  if (!scratch) throw std::bad_alloc();

  plan_ = fftw_plan_many_dft(3, n, nbatch_,
                             /*in*/  scratch, embed, /*istride*/1, /*idist*/dist_,
                             /*out*/ scratch, embed, /*ostride*/1, /*odist*/dist_,
                             direction_, flags);
  fftw_free(scratch);
}

BatchFFTDriver::~BatchFFTDriver() {
  if (plan_) fftw_destroy_plan(plan_);
  if (threads_inited_) fftw_cleanup_threads();
}

void BatchFFTDriver::exec(cplx* data_in, cplx* data_out, const double scale) const {
  fftw_execute_dft(plan_,
    reinterpret_cast<fftw_complex*>(data_in),
    reinterpret_cast<fftw_complex*>(data_out));
  const size_t total = size_t(nbatch_ * nr1_ * nr2_ * nr3_);

  // WK: scale the output. later we add an parallel version if needed
  //std::transform(/*std::execution::par_unseq,*/ // WK: conflict with nvc++
  //               data_out, data_out + total, data_out, [scale](auto z){ return z * scale; });
}


} // namespace bkt::fft