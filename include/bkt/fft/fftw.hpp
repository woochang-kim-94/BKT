#pragma once
#include <fftw3.h>
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"

namespace bkt::fft {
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
    FFTDriver(int nr1, int nr2, int nr3, int direction, int nthreads = 1);
    ~FFTDriver();
  
    // out-of-place; you can pass the same pointer for in-place
    void exec(cplx* data_in, cplx* data_out, double scale = 1.0) const;
  
  private:
    int _nr1{}, _nr2{}, _nr3{};
    int _direction{}; 
    int _dist{};      // == nr1*nr2*nr3
    bool _threads_inited{false};
    fftw_plan _plan{nullptr};
  };

/** 
 * @brief Class for batched 3D inverse FFT from G-space to R-space using FFTW_BACKWARD
 */
class BatchFFTDriver {
public:
  /**
   * @brief Batched 3D inverse FFT from G-space to R-space using FFTW_BACKWARD
   * @param nbnd number of bands (howmany)
   * @param nr1 number of grid points in the first dimension
   * @param nr2 number of grid points in the second dimension
   * @param nr3 number of grid points in the third dimension
   * @param direction FFT direction: -1 for forward, +1 for backward
   * @param nthreads number of threads to use (default is 1)
   */
  BatchFFTDriver(int nbnd, int nr1, int nr2, int nr3, int direction, int nthreads=1);
  ~BatchFFTDriver();

  // in/out are row-major [nbnd][nr1][nr2][nr3], may be the same pointer
  void exec(cplx* data_in, cplx* data_out, const double scale=1.0) const;

  // non-copyable
  BatchFFTDriver(const BatchFFTDriver&) = delete;
  BatchFFTDriver& operator=(const BatchFFTDriver&) = delete;

private:
  int _nbnd, _nr1, _nr2, _nr3;
  int _dist;                 // nr1*nr2*nr3
  int _direction;          // FFTW_FORWARD or FFTW_BACKWARD
  bool _threads_inited{false};
  fftw_plan _plan{nullptr};
};

/**  
* @brief Helper function to put unkg into fftbox
* @param gvecs g-vectors in Miller indices (ng, 3)
* @param unkg wavefunctions in G-space (nbnd, ng)
* @param nbnd number of bands
* @param ng number of g-vectors
* @param fftbox output fftbox (nbnd , nr1, nr2, nr3); should be zero-initialized
*/
void put_FFTbox(
  bkt::mdspan<int, bkt::dyn, bkt::dyn> gvecs,   
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> unkg,
  size_t nbnd, size_t ng,
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> fftbox);

} // namespace bkt::fft