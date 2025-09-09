#include "blochtools/common.hpp"
#include "blochtools/mdspan.hpp"
#include <fftw3.h>
#include <H5Cpp.h>
using namespace H5;


int main() {
  std::cout << "  Testing program for environment setup and various modules including FFTW, mdspan, and hdf5" << std::endl;

  std::cout << "HDF5 IO with mdspan testing" << std::endl;

  // Open file and dataset
  // The file name must be a constant expression
  const std::string filename = "./example.h5";
  const std::string dataset_name = "complex_data";
  
  H5File file(filename, H5F_ACC_RDONLY);
  DataSet dataset = file.openDataSet(dataset_name);
  
  // Get shape
  DataSpace dataspace = dataset.getSpace();
  hsize_t dims[5];
  int ndims = dataspace.getSimpleExtentDims(dims);

  if (ndims != 5 || dims[4] != 2) {
      std::cerr << "Expected shape (N0, N1, N2, N3, 2), got something else\n";
      return 1;
  }

  // Below we do some implicit conversions, so we need to be careful
  size_t N0 = dims[0], N1 = dims[1], N2 = dims[2], N3 = dims[3];
  size_t total = N0 * N1 * N2 * N3;

  // Allocate aligned memory
  auto raw_in = bkt::AlignedAllocator<bkt::cplx>::allocate(total);
  dataset.read(raw_in, PredType::NATIVE_DOUBLE);
  // Note! raw_in is a complex array and the dataset is stored as double array with last dimension of size 2. Thus we read directly into the complex array.
  // This works because std::complex is guaranteed to be stored as two consecutive doubles.
  // However, be cautious with endianness and alignment issues in more complex scenarios.

  // Wrap with mdspan (row-major)
  //bkt::md::mdspan<bkt::cplx, bkt::md::extents<size_t, cuda::std::dynamic_extent, cuda::std::dynamic_extent>> tensor_in(raw_in, N1, N2);
  bkt::mdspan<bkt::cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> tensor_in(raw_in, N0, N1, N2, N3);

  std::cout << "Stored shape: (" << N0 << ", " << N1 << ", " << N2 << ", " << N3 << ")\n";
  std::cout << "Stored tensor\n";
  std::cout << "data[0,0,0,0] =" << tensor_in(0,0,0,0) << "\n";
  std::cout << "data[1,2,2,2] =" << tensor_in(1,2,2,2) << "\n";
  std::cout << "data[1,1,1,1] =" << tensor_in(1,1,1,1) << "\n";
  std::cout << "data[0,1,2,1] =" << tensor_in(0,1,2,1) << "\n";
  std::cout << "data[1,0,1,2] =" << tensor_in(1,0,1,2) << "\n"; 
  std::cout << "\n\n";

  // Clean up
  bkt::AlignedAllocator<bkt::cplx>::deallocate(raw_in);



  return 0;
}
