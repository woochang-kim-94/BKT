#include <ctime>
#include <iomanip>
#include <format>
#include <algorithm>
#include <fftw3.h>
#include <H5Cpp.h>
using namespace H5;
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"

#ifndef GIT_COMMIT_HASH
#define GIT_COMMIT_HASH "unknown"
#endif

/** 
* @brief 
* @param data 
* @param nbnd 
* @param nr1 
* @param nr2 
* @param nr3 
* @param nthreads 
*/
void batched_ifft3_g2r(cplx* data,
  int nbnd, int nr1, int nr2, int nr3,
  double scale = 1.0,
  int nthreads = 1)
{
if (nthreads > 1) { fftw_init_threads(); fftw_plan_with_nthreads(nthreads); }

int n[3] = { nr1, nr2, nr3 };
int howmany = nbnd;
int inembed[3] = { nr1, nr2, nr3 }; // physical dimensions of the input array. without padding it is the same as n
int onembed[3] = { nr1, nr2, nr3 }; // physical dimensions of the output array. without padding it is the same as n
int istride = 1, ostride = 1; // step between consecutive points within a single transform
int idist = nr1 * nr2 * nr3; // jump between bands
int odist = nr1 * nr2 * nr3; // jump between bands

// Note, the unk(G) to unk(r) fft plan is always the same regardless of k-point
// so we can reuse it throughout the ik loop in the IO part. Later we should seperate this part
// to the outside of the ik loop.
fftw_plan p = fftw_plan_many_dft(
/*rank*/3, n, howmany,
reinterpret_cast<fftw_complex*>(data), inembed, 
istride, idist,
reinterpret_cast<fftw_complex*>(data), onembed, 
ostride, odist,
FFTW_BACKWARD, FFTW_ESTIMATE);

fftw_execute(p);
fftw_destroy_plan(p);

// normalize to your convention:
const size_t total = size_t(nbnd * nr1 * nr2 * nr3);

std::transform(data, data + total, data,
  [scale](auto x){ return x * scale; });

if (nthreads > 1) fftw_cleanup_threads();
}



/**  
* Function to put unkg into fftbox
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


int main(int argc, char** argv) {
  std::time_t now = std::time(nullptr);
  std::cout << "     Starts on: " << std::asctime(std::localtime(&now));
  std::cout <<
  R"( 
        ____   _  __ _______ 
       |  _ \ | |/ /|__   __|
       | |_) || ' /    | |   
       |  _ < |  <     | |   
       | |_) || . \    | |   
       |____/ |_|\_\   |_|   
  )" << "\n";

  std::cout << "     Git commit: " << GIT_COMMIT_HASH << "\n\n";

  std::cout << "     Woochang Kim (2025) \n";
  std::cout << "     woochang_kim@berkeley.edu \n\n";

  std::cout << "\n\n\n";
  std::cout << "     Testing batch 3D FFT (ifft) ... \n\n\n";


  
  std::string test_file = "./batch3dfft_test_data.h5";
  H5File file(test_file, H5F_ACC_RDONLY);

  // get the input data
  DataSet input_DataSet = file.openDataSet("input");
  DataSpace input_DataSpace = input_DataSet.getSpace();
  
  hsize_t dims[5];
  int ndims = input_DataSpace.getSimpleExtentDims(dims);

  if (ndims != 5) {
      std::cerr << "Expected shape input is 5D tensor, got something else\n";
      return 1;
  }

  // Below we do some implicit conversions, so we need to be careful
  size_t nbnd = dims[0], nr1 = dims[1], nr2 = dims[2], nr3 = dims[3]; 
  // print out the shape
  std::cout << std::format("  input shape: (nbnd, nr1, nr2, nr3) = ({}, {}, {}, {})\n", nbnd, nr1, nr2, nr3);

  // Allocate aligned memory
  auto raw_in = bkt::AlignedAllocator<cplx>::allocate(nbnd * nr1 * nr2 * nr3);
  input_DataSet.read(raw_in, PredType::NATIVE_DOUBLE);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> in_fftbox(raw_in, nbnd, nr1, nr2, nr3);
  

  DataSet output_DataSet = file.openDataSet("ifft_output");
  auto raw_out = bkt::AlignedAllocator<cplx>::allocate(nbnd * nr1 * nr2 * nr3);
  output_DataSet.read(raw_out, PredType::NATIVE_DOUBLE);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> out_fftbox(raw_out, nbnd, nr1, nr2, nr3);
  // print out a few values of input data
  std::cout << std::scientific << std::setprecision(6);
  std::cout << "Some values from the input data:\n";
  for (size_t ibnd = 0; ibnd < std::min(nbnd, size_t(2)); ++ibnd) {
      std::cout << "Band " << ibnd << ":\n";
      for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
          for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
              for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
                  std::cout << "  in_fftbox(" << ibnd << "," << ix << "," << iy << "," << iz << ") = " 
                            << in_fftbox(ibnd, ix, iy, iz) << "\n";
              }
          }
      }
  }

  // put to the FFTbox for fft
  batched_ifft3_g2r(in_fftbox.data_handle(), nbnd, nr1, nr2, nr3, 1.0);
  
  // print out a few values for visual inspection
  std::cout << "\n\n";
  std::cout << std::scientific << std::setprecision(6);
  std::cout << "Some values from the IFFT result:\n";
  for (size_t ibnd = 0; ibnd < std::min(nbnd, size_t(2)); ++ibnd) {
      std::cout << "Band " << ibnd << ":\n";
      for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
          for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
              for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
                  std::cout << "  in_fftbox(" << ibnd << "," << ix << "," << iy << "," << iz << ") = " 
                            << in_fftbox(ibnd, ix, iy, iz) << "\n";
              }
          }
      }
  }
  std::cout << "\n\n";
  std::cout << "Some values from the IFFT reference result:\n";
  for (size_t ibnd = 0; ibnd < std::min(nbnd, size_t(2)); ++ibnd) {
      std::cout << "Band " << ibnd << ":\n";
      for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
          for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
              for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
                  std::cout << "  out_fftbox(" << ibnd << "," << ix << "," << iy << "," << iz << ") = " 
                            << out_fftbox(ibnd, ix, iy, iz) << "\n";
              }
          }
      }
  }



  // compare the result
  // we use a simple max abs diff here
  double max_abs_diff = 0.0;
  for (size_t ibnd = 0; ibnd < nbnd; ++ibnd) {
      for (size_t ix = 0; ix < nr1; ++ix) {
          for (size_t iy = 0; iy < nr2; ++iy) {
              for (size_t iz = 0; iz < nr3; ++iz) {
                  double diff = std::abs(in_fftbox(ibnd, ix, iy, iz) - out_fftbox(ibnd, ix, iy, iz));
                  if (diff > max_abs_diff) {
                      max_abs_diff = diff;
                      std::cout << std::scientific << std::setprecision(6);
                      std::cout << "New max abs diff: " << max_abs_diff << " at ("
                                << ibnd << "," << ix << "," << iy << "," << iz << ")\n";
                  }

              }
          }
      }
  }
  std::cout << std::scientific << std::setprecision(6);
  std::cout << "Max abs diff: " << max_abs_diff << "\n";
  assert(max_abs_diff < bkt::phys::TOL6 && "Max abs diff is too large!");



  // Clean up for this k-point
  free(raw_in);
  free(raw_out);
  std::cout << "\n";
  std::cout << "\n";
  now = std::time(nullptr);
  std::cout << "     This run was termiated on: " << std::asctime(std::localtime(&now)) << "\n";

  std::cout << "=------------------------------------------------------------------------------=\n";
  std::cout << "   JOB DONE. \n";
  std::cout << "=------------------------------------------------------------------------------=\n";
  return 0;
}
