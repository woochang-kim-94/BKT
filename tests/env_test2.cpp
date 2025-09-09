// test_build.cpp
#include "blochtools/common.hpp"
#include "blochtools/mdspan.hpp"
#include <fftw3.h>


int main() {
  std::cout << "  Testing program for environment setup and various modules including FFTW, xtensor" << std::endl;

  std::cout << "    mdspan testing" << std::endl;

  const std::size_t N1 = 4, N2 = 4;
  const std::size_t total = N1 * N2;

  // Allocate aligned memory
  auto raw_in = bkt::AlignedAllocator<bkt::cplx>::allocate(total);

  // Wrap with mdspan (row-major)
  std::vector<std::size_t> shape = {N1, N2};
  //bkt::md::mdspan<bkt::cplx, bkt::md::extents<size_t, cuda::std::dynamic_extent, cuda::std::dynamic_extent>> tensor_in(raw_in, N1, N2);
  bkt::mdspan<bkt::cplx, bkt::dyn, bkt::dyn> tensor_in(raw_in, N1, N2);
  std::cout << "Input tensor before init:\n";
  for (std::size_t i = 0; i < N1; ++i) {
      for (std::size_t j = 0; j < N2; ++j) {
      std::cout << tensor_in(i, j) << " ";
      }
      std::cout << "\n";
  }

  // assign values using xtensor
  for (std::size_t i = 0; i < N1; ++i) {
      for (std::size_t j = 0; j < N2; ++j) {
      tensor_in(i, j) = bkt::cplx((double)i, (double)j);
      }
  }

  // Print original tensor
  std::cout << "Input tensor before init:\n";
  for (std::size_t i = 0; i < N1; ++i) {
      for (std::size_t j = 0; j < N2; ++j) {
      std::cout << tensor_in(i, j) << " ";
      }
      std::cout << "\n";
  }
  std::cout << "Input buffer array:\n";
  for (std::size_t i = 0; i < total; ++i) {
      std::cout << raw_in[i] << ",";
  }
  std::cout << "\n\n";



  std::cout << "  FFTW testing" << std::endl;
  // Allocate aligned memory for the output data
  auto raw_out = bkt::AlignedAllocator<bkt::cplx>::allocate(total);
  
  // Create FFTW plan (out-of-place)
  fftw_plan plan = fftw_plan_dft_2d(
    N1, N2,
    reinterpret_cast<fftw_complex*>(raw_in),
    reinterpret_cast<fftw_complex*>(raw_out),
    FFTW_FORWARD, FFTW_ESTIMATE
  );

  fftw_execute(plan);
  fftw_destroy_plan(plan);
  
  // Wrap the output with xtensor (row-major)
  cuda::std::mdspan<bkt::cplx, cuda::std::extents<size_t, N1, N2>> tensor_out(raw_out);
  
  
  // Print output tensor
  std::cout << "output tensor after fft:\n";
  for (std::size_t i = 0; i < N1; ++i) {
      for (std::size_t j = 0; j < N2; ++j) {
      std::cout << tensor_out(i, j) << " ";
      }
      std::cout << "\n";
  }





  // Clean up
  bkt::AlignedAllocator<bkt::cplx>::deallocate(raw_in);
  bkt::AlignedAllocator<bkt::cplx>::deallocate(raw_out);



  return 0;
}
