#include <H5Cpp.h>
#include "bkt/common.hpp"


namespace bkt {

inline void write_kexx(const std::string& path,
                      const cplx* Kexx_raw,
                      hsize_t nk, hsize_t nq, hsize_t nb)
{
  const hsize_t dims[7] = {nk, nq, nb, nb, nb, nb, 2}; // trailing 2 = Re, Im

  H5::H5File   file(path, H5F_ACC_TRUNC);
  H5::DataSpace space(7, dims);
  H5::DataSet   dset = file.createDataSet("Kexx",
                          H5::PredType::NATIVE_DOUBLE, space);

  // Here we exploit the fact that std::complex is stored as two consecutive doubles.
  // This is compiler dependent but works for all major compilers.
  const double* buf = reinterpret_cast<const double*>(Kexx_raw);
  dset.write(buf, H5::PredType::NATIVE_DOUBLE);
}

} // namespace bkt