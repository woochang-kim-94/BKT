#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"
#include <fftw3.h>
#include <H5Cpp.h>
using namespace H5;


int main() {
  std::cout << "Testing program for QE I/O with hdf5" << std::endl;

  // Open file and dataset
  // The file name must be a constant expression
  
  H5File file("./wfc1.hdf5", H5F_ACC_RDONLY);
  DataSet dataset = file.openDataSet("evc");
  
  // Get shape
  DataSpace dataspace = dataset.getSpace();
  hsize_t dims[2];
  int ndims = dataspace.getSimpleExtentDims(dims);

  if (ndims != 2) {
      std::cerr << "Expected shape evc is 2D tensor, got something else\n";
      return 1;
  }

  // Below we do some implicit conversions, so we need to be careful
  size_t nbnd = dims[0], _ng2 = dims[1]; 
  size_t ng = (size_t) _ng2 / 2; // ng is the number of G-vectors
  // currently coeff is like (re im re im re im ...) so the dims[1] is actually 2 * ng
  std::cout << "nbnd = " << nbnd << ", ng = " << ng << std::endl;

  // Allocate aligned memory
  auto raw_in = bkt::AlignedAllocator<bkt::cplx>::allocate(nbnd * ng);
  dataset.read(raw_in, PredType::NATIVE_DOUBLE);
  // WK: raw_in is a complex array and the dataset is stored as double array with last dimension of size 2. Thus we read directly into the complex array.
  // This works because std::complex is guaranteed (?) to be stored as two consecutive doubles.

  // Wrap with mdspan (row-major)
  //bkt::md::mdspan<bkt::cplx, bkt::md::extents<size_t, cuda::std::dynamic_extent, cuda::std::dynamic_extent>> tensor_in(raw_in, N1, N2);
  bkt::mdspan<bkt::cplx, bkt::dyn, bkt::dyn> unkg(raw_in, nbnd, ng);

  for (size_t ibnd = 0; ibnd < nbnd; ibnd++) {
    std::cout << "nbnd = " << ibnd << ", ng = 0:5" << std::endl;
    for (size_t ig = 0; ig < 5; ig++) {
      std::cout << unkg(ibnd,ig) << " ";
    }
    std::cout << std::endl;
  }

  // Clean up
  bkt::AlignedAllocator<bkt::cplx>::deallocate(raw_in);

  return 0;
}
