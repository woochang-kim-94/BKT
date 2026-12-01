#pragma once
#if defined(BKT_CUDA)
  #include <cufft.h>
#else
  #include <fftw3.h>
#endif
#include <stdexcept>
#include <string>
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"

namespace bkt::fft {

/**
 * @brief FFTW planning effort, by name.
 *
 * Measured on a 45x45x135 box: FFTW_PATIENT spends ~7 s building the plan to
 * make the transforms ~1.4x faster, against a pair loop that runs in 0.3 s. It
 * is a large net loss for anything but a very long run, and it is also the
 * source of the ~5e-16 run-to-run irreproducibility noted earlier in this
 * project, since the plan chosen depends on machine timings. "estimate" is
 * therefore the default; "patient" remains available for production runs where
 * the transform count is large enough to amortise it.
 *
 * FFTW_UNALIGNED is always set: exec() is called on slices at offsets of nfft
 * into a larger array, and those are only SIMD-aligned when nfft is a multiple
 * of 4 -- a property of the FFT grid, not something the code can guarantee.
 */
#if defined(BKT_CUDA)
inline unsigned plan_flags(const std::string& effort) {
  if (effort == "estimate" || effort == "measure" || effort == "patient") return 0;   // cuFFT has no effort levels
  throw std::runtime_error("fft_plan must be estimate, measure or patient, got: " + effort);
}
constexpr unsigned FFT_DEFAULT_FLAGS = 0;
#else
inline unsigned plan_flags(const std::string& effort) {
  if (effort == "estimate") return FFTW_ESTIMATE | FFTW_UNALIGNED;
  if (effort == "measure")  return FFTW_MEASURE  | FFTW_UNALIGNED;
  if (effort == "patient")  return FFTW_PATIENT  | FFTW_UNALIGNED;
  throw std::runtime_error("fft_plan must be estimate, measure or patient, got: " + effort);
}
constexpr unsigned FFT_DEFAULT_FLAGS = FFTW_ESTIMATE | FFTW_UNALIGNED;
#endif

  /**
   * @brief Class to handle 3D FFT using FFTW
   */
class FFTDriver {
  public:
    /**
     * @brief Constructor for FFTDriver
     * @param nr1 number of grid points in the first dimension
     * @param nr2 number of grid points in the second dimension
     * @param nr3 number of grid points in the third dimension
     * @param direction FFT direction: -1 for forward, +1 for backward
     * @param nthreads number of threads to use (default is 1)
     */
    FFTDriver(int nr1, int nr2, int nr3, int direction, int nthreads = 1,
              unsigned flags = FFT_DEFAULT_FLAGS);
    ~FFTDriver();
  
    // out-of-place; you can pass the same pointer for in-place
    void exec(cplx* data_in, cplx* data_out, double scale = 1.0) const;

    size_t nr1()  const noexcept { return size_t(nr1_); }
    size_t nr2()  const noexcept { return size_t(nr2_); }
    size_t nr3()  const noexcept { return size_t(nr3_); }
    size_t nfft() const noexcept { return size_t(dist_); }
  
  private:
    int nr1_{}, nr2_{}, nr3_{};
    int direction_{}; 
    int dist_{};      // == nr1*nr2*nr3
    bool threads_inited_{false};
#if defined(BKT_CUDA)
    cufftHandle plan_{};
#else
    fftw_plan plan_{nullptr};
#endif
  };

/** 
 * @brief Class for batched 3D inverse FFT from G-space to R-space using FFTW_BACKWARD
 */
class BatchFFTDriver {
public:
  /**
   * @brief Batched 3D inverse FFT from G-space to R-space using FFTW_BACKWARD
   * @param nbatch FFTW's `howmany`. This is the *composite* count of independent
   *        fields to transform, not a band count: for spinor wavefunctions it is
   *        nbnd * npol, since each spinor component is an independent scalar
   *        field on the same grid. For nbnd = 1 it is just nbnd.
   * @param nr1 number of grid points in the first dimension
   * @param nr2 number of grid points in the second dimension
   * @param nr3 number of grid points in the third dimension
   * @param direction FFT direction: -1 for forward, +1 for backward
   * @param nthreads number of threads to use (default is 1)
   */
  BatchFFTDriver(int nbatch, int nr1, int nr2, int nr3, int direction, int nthreads=1,
                 unsigned flags = FFT_DEFAULT_FLAGS);
  ~BatchFFTDriver();

  // in/out are row-major [nbatch][nr1][nr2][nr3], may be the same pointer.
  // The plan uses istride = 1 and idist = nr1*nr2*nr3, so the three grid axes
  // must be the innermost, contiguous axes and the batches must follow one
  // another with no padding.
  void exec(cplx* data_in, cplx* data_out, const double scale=1.0) const;

  // non-copyable
  BatchFFTDriver(const BatchFFTDriver&) = delete;
  BatchFFTDriver& operator=(const BatchFFTDriver&) = delete;

private:
  int nbatch_, nr1_, nr2_, nr3_;
  int dist_;                 // nr1*nr2*nr3
  int direction_;          // -1 forward (e^{-iG.r}), +1 backward
  bool threads_inited_{false};
#if defined(BKT_CUDA)
  cufftHandle plan_{};
#else
  fftw_plan plan_{nullptr};
#endif
};

/**  
* @brief Helper function to put unkg into fftbox
*
* Both spinor components share one G-sphere, so `gvecs` carries no component
* axis: the ipol loop reuses the same Miller indices. Sizes are taken from the
* extents of `unkg`, so a shape mismatch cannot be expressed.
*
* @param gvecs g-vectors in Miller indices (ng, 3)
* @param unkg wavefunctions in G-space (nbnd, npol, ng)
* @param fftbox output fftbox (nbnd, npol, nr1, nr2, nr3); should be zero-initialized
*/
void put_FFTbox(
  bkt::mdspan<int, bkt::dyn, bkt::dyn> gvecs,   
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn> unkg,
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> fftbox);

} // namespace bkt::fft