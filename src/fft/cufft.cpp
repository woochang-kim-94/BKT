// cuFFT behind the FFTDriver interface (gpu_backend_notes 5.6). Compiled in
// place of fftw.cpp under BKT_CUDA. Same sign convention as FFTW: direction
// -1 is e^{-iG.r} (CUFFT_FORWARD), +1 is e^{+iG.r} (CUFFT_INVERSE); both
// unnormalised. Plans are created once per shape at startup.
#include "bkt/fft/fftw.hpp"
#include <stdexcept>

namespace bkt::fft {

namespace {
void check(cufftResult r, const char* what) {
  if (r != CUFFT_SUCCESS) throw std::runtime_error(std::string("cuFFT: ") + what);
}
} // namespace

FFTDriver::FFTDriver(int nr1, int nr2, int nr3, int direction, int nthreads, unsigned flags)
: nr1_(nr1), nr2_(nr2), nr3_(nr3), direction_(direction), dist_(nr1*nr2*nr3) {
  (void)nthreads; (void)flags;
  check(cufftPlan3d(&plan_, nr1_, nr2_, nr3_, CUFFT_Z2Z), "plan3d");
}
FFTDriver::~FFTDriver() { cufftDestroy(plan_); }

void FFTDriver::exec(cplx* data_in, cplx* data_out, double scale) const {
  (void)scale;
  check(cufftExecZ2Z(plan_, reinterpret_cast<cufftDoubleComplex*>(data_in),
                     reinterpret_cast<cufftDoubleComplex*>(data_out),
                     direction_ < 0 ? CUFFT_FORWARD : CUFFT_INVERSE), "exec");
}

BatchFFTDriver::BatchFFTDriver(int nbatch, int nr1, int nr2, int nr3, int direction, int nthreads, unsigned flags)
: nbatch_(nbatch), nr1_(nr1), nr2_(nr2), nr3_(nr3), dist_(nr1*nr2*nr3), direction_(direction) {
  (void)nthreads; (void)flags;
  int n[3] = { nr1_, nr2_, nr3_ };
  // batches follow one another with no padding: stride 1, dist nr1*nr2*nr3
  check(cufftPlanMany(&plan_, 3, n, n, 1, dist_, n, 1, dist_, CUFFT_Z2Z, nbatch_), "planMany");
}
BatchFFTDriver::~BatchFFTDriver() { cufftDestroy(plan_); }

void BatchFFTDriver::exec(cplx* data_in, cplx* data_out, double scale) const {
  (void)scale;
  check(cufftExecZ2Z(plan_, reinterpret_cast<cufftDoubleComplex*>(data_in),
                     reinterpret_cast<cufftDoubleComplex*>(data_out),
                     direction_ < 0 ? CUFFT_FORWARD : CUFFT_INVERSE), "execMany");
}

} // namespace bkt::fft
