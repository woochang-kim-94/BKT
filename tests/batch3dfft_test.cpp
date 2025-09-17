#include <ctime>
#include <iomanip>
#include <format>
#include <algorithm>
#include <H5Cpp.h>
using namespace H5;
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/fft/fftw.hpp"

#ifndef GIT_COMMIT_HASH
#define GIT_COMMIT_HASH "unknown"
#endif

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
  std::cout << std::format("     input shape: (nbnd, nr1, nr2, nr3) = ({}, {}, {}, {})\n", nbnd, nr1, nr2, nr3);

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
  std::cout << "     Some values from the input data:\n";
  for (size_t ibnd = 0; ibnd < std::min(nbnd, size_t(2)); ++ibnd) {
      std::cout << "     Band " << ibnd << ":\n";
      for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
          for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
              for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
                  std::cout << "     in_fftbox(" << ibnd << "," << ix << "," << iy << "," << iz << ") = " 
                            << in_fftbox(ibnd, ix, iy, iz) << "\n";
              }
          }
      }
  }
  // copy for single fft test
  auto single = bkt::AlignedAllocator<cplx>::allocate(nr1 * nr2 * nr3);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn> single_view(single, nr1, nr2, nr3);
  // copy the first band
  std::copy(&in_fftbox(0,0,0,0), &in_fftbox(0,0,0,0) + nr1 * nr2 * nr3, single);
  bkt::fft::FFTDriver fft_driver(nr1, nr2, nr3, +1);
  // do inplace fft
  fft_driver.exec(single, single, 1.0);
  std::cout << "\n\n";
  std::cout << "     Some values from the single FFT result (first band):\n";
  for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
      for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
          for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
              std::cout << "     single(" << ix << "," << iy << "," << iz << ") = " 
                          << single[ix * (nr2 * nr3) + iy * nr3 + iz] << "\n";
          }
      }
  }
  // Test the error
  double max_abs_diff_single = 0.0;
  for (size_t ix = 0; ix < nr1; ++ix) {
      for (size_t iy = 0; iy < nr2; ++iy) {
          for (size_t iz = 0; iz < nr3; ++iz) {
              double diff = std::abs(single_view(ix, iy, iz) - out_fftbox(0, ix, iy, iz));
              if (diff > max_abs_diff_single) {
                  max_abs_diff_single = diff;
              }
          }
      }
  }
  std::cout << std::scientific << std::setprecision(6);
  std::cout << "     Max abs diff (single FFT test): " << max_abs_diff_single << "\n";
  assert(max_abs_diff_single < bkt::phys::TOL6 && "Max abs diff is too large for single FFT test!");



  // make plan for fft
  bkt::fft::BatchedIFFT_G2R_FFTW ifft_driver(nbnd, nr1, nr2, nr3, 1);
  double scale = 1.0;
  ifft_driver.exec(in_fftbox.data_handle(), in_fftbox.data_handle(), scale);
  
  // print out a few values for visual inspection
  std::cout << "\n\n";
  std::cout << std::scientific << std::setprecision(6);
  std::cout << "     Some values from the IFFT result:\n";
  for (size_t ibnd = 0; ibnd < std::min(nbnd, size_t(2)); ++ibnd) {
      std::cout << "     Band " << ibnd << ":\n";
      for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
          for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
              for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
                  std::cout << "     in_fftbox(" << ibnd << "," << ix << "," << iy << "," << iz << ") = " 
                            << in_fftbox(ibnd, ix, iy, iz) << "\n";
              }
          }
      }
  }
  std::cout << "\n\n";
  std::cout << "     Some values from the IFFT reference result:\n";
  for (size_t ibnd = 0; ibnd < std::min(nbnd, size_t(2)); ++ibnd) {
      std::cout << "     Band " << ibnd << ":\n";
      for (size_t ix = 0; ix < std::min(nr1, size_t(2)); ++ix) {
          for (size_t iy = 0; iy < std::min(nr2, size_t(2)); ++iy) {
              for (size_t iz = 0; iz < std::min(nr3, size_t(5)); ++iz) {
                  std::cout << "     out_fftbox(" << ibnd << "," << ix << "," << iy << "," << iz << ") = " 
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
                      std::cout << "     New max abs diff: " << max_abs_diff << " at ("
                                << ibnd << "," << ix << "," << iy << "," << iz << ")\n";
                  }

              }
          }
      }
  }
  std::cout << std::scientific << std::setprecision(6);
  std::cout << "     Max abs diff: " << max_abs_diff << "\n";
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
