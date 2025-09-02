#include <xtensor/containers/xarray.hpp>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>
#include <xtensor/io/xio.hpp>
#include <blochtools/utils/aligned_allocator.hpp>
#include <complex>
#include <iostream>
#include <vector>
//#include <cstdlib>
//#include <memory>
//#include <cassert>
//#include <cstddef>
//#include <iomanip>
#include <fftw3.h>

  // Align to 64-byte for AVX512 etc
constexpr std::size_t ALIGNMENT = 64;

int main() {
  std::cout << "  Testing program for environment setup and various modules including FFTW, xtensor" << std::endl;


  std::cout << "    xtensor testing" << std::endl;

  using complexd = std::complex<double>;
  using cplxalloc = blochtools::utils::AlignedAllocator<complexd>;
  constexpr std::size_t N1 = 4, N2 = 4;
  constexpr std::size_t total = N1 * N2;

  // Allocate aligned memory
  void* raw_in = cplxalloc::allocate(total, ALIGNMENT);
  complexd* aligned_in = reinterpret_cast<complexd*>(raw_in);

  // Initialize with some values
  //for (std::size_t i = 0; i < total; ++i) {
  //  // we assign the row index for real and the column index for imag
  //  int re_part = i / N2; // row index
  //  int im_part = i % N2; // column index
  //  // we need to cast above things to double to avoid ambiguity
  //  aligned_in[i] = complexd((double)re_part, (double)im_part);
  //}

  // Wrap with xtensor (row-major)
  std::vector<std::size_t> shape = {N1, N2};
  auto tensor_in = xt::adapt(aligned_in, total, xt::no_ownership(), shape);
  std::cout << "Input tensor before init:\n" << tensor_in << "\n\n";

  // assign values using xtensor
  for (std::size_t i = 0; i < N1; ++i) {
      for (std::size_t j = 0; j < N2; ++j) {
      tensor_in(i, j) = complexd((double)i, (double)j);
      }
  }

  // Print original tensor
  std::cout << "Input tensor after init:\n" << tensor_in << "\n\n";
  std::cout << "Input buffer array:\n";
  for (std::size_t i = 0; i < total; ++i) {
      std::cout << aligned_in[i] << ",";
  }
  std::cout << "\n\n";



  std::cout << "  FFTW testing" << std::endl;
  // Allocate aligned memory for the output data
  void* raw_out = cplxalloc::allocate(total, ALIGNMENT);
  complexd* aligned_out = reinterpret_cast<complexd*>(raw_out);
  
  // Create FFTW plan (out-of-place)
  fftw_plan plan = fftw_plan_dft_2d(
    N1, N2,
    reinterpret_cast<fftw_complex*>(aligned_in),
    reinterpret_cast<fftw_complex*>(aligned_out),
    FFTW_FORWARD, FFTW_ESTIMATE
  );

  fftw_execute(plan); // Execute the FFTW plan
  fftw_destroy_plan(plan); // Clean up the plan
  
  // Wrap the output with xtensor (row-major)
  auto tensor_out = xt::adapt(aligned_out, total, xt::no_ownership(), shape);

  // Print original tensor
  std::cout << "Original output tensor:\n" << tensor_out << "\n\n";


  // Do some slicing (e.g., first 2 slabs along N1 axis)
  auto slice = xt::view(tensor_in, xt::range(0,2), xt::all());
  std::cout << "Slice (0:2, :):\n" << slice << "\n\n";

  // Modify a slice
  slice += complexd(1.0, 1.0);
  std::cout << "Modified original tensor:\n" << tensor_in << "\n\n";

  // Clean up
  cplxalloc::deallocate(aligned_in);
  cplxalloc::deallocate(aligned_out);



  return 0;
}
