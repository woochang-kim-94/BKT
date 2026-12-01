#pragma once
#include <H5Cpp.h>
#include <cassert>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>
#include "bkt/types.hpp"
#include "bkt/constants.hpp"
#include "bkt/mdspan.hpp"

namespace bkt {

// WK: we assume the wfc file is in prefix + ".save/wfc{ik+1}.hdf5"
// WK: we assume the dataset name is "evc"
// WK: we assume the shape of evc is (nbnd, 2*npol*ng) where ng is the number of g-vectors
// WK: we assume the data type of evc is double (real and imaginary parts interleaved)
inline std::string wfc_path(const std::string& prefix, size_t ik) {
  return prefix + std::format(".save/wfc{}.hdf5", ik + 1);
}

/**
 * @brief Number of G-vectors of k-point ik, from the shape of evc alone (no
 *        values are read), with the file checked against the run: npol and
 *        the band window.
 */
inline size_t read_ng(const std::string& prefix, size_t ik,
                      size_t band_offset, size_t nbnd, size_t npol)
{
  const std::string wfc_file = wfc_path(prefix, ik);
  H5::H5File file(wfc_file, H5F_ACC_RDONLY);
  H5::DataSpace evc_DataSpace = file.openDataSet("evc").getSpace();
  hsize_t dims[2];
  if (evc_DataSpace.getSimpleExtentNdims() != 2)
    throw std::runtime_error(wfc_file + ": expected evc to be a 2D dataset");
  evc_DataSpace.getSimpleExtentDims(dims);

  // Cross-check the file's own npol against what the input asked for.
  // Getting this wrong silently halves or doubles ng, so make it an error.
  int npol_file = 1;
  file.openAttribute("npol").read(H5::PredType::NATIVE_INT, &npol_file);
  if (size_t(npol_file) != npol)
    throw std::runtime_error(std::format("{0}: npol mismatch, file has {1}, input implies {2}",
                                         wfc_file, npol_file, npol));
  const size_t nbnd_file = dims[0];
  if (band_offset + nbnd > nbnd_file)
    throw std::runtime_error(std::format("{0} has {1} bands; the requested window needs "
                                         "bands {2}..{3}", wfc_file, nbnd_file,
                                         band_offset + 1, band_offset + nbnd));
  // dims[1] = 2 * npol * ng: the 2 is (re, im), the npol is the spinor
  // components stored back to back within each band row.
  return size_t(dims[1]) / (2 * npol);
}

/**
 * @brief Read u_nk(G) of the band window and the Miller indices of k-point ik
 *        into caller-owned storage: unkg (nbnd, npol, ng), miller (ng, 3).
 */
inline void read_unkg(const std::string& prefix, size_t ik,
                      size_t band_offset, size_t nbnd, size_t npol, size_t ng,
                      cplx* unkg_raw, int* miller)
{
  const std::string wfc_file = wfc_path(prefix, ik);
  H5::H5File file(wfc_file, H5F_ACC_RDONLY);
  H5::DataSet evc_DataSet = file.openDataSet("evc");
  H5::DataSpace evc_DataSpace = evc_DataSet.getSpace();
  // Read the window only. evc rows are bands, so this is a contiguous slab
  // and HDF5 does not touch the rest of the dataset.
  {
    hsize_t off[2]   = {hsize_t(band_offset), 0};
    hsize_t count[2] = {hsize_t(nbnd), hsize_t(2 * npol * ng)};
    H5::DataSpace mem(2, count);
    evc_DataSpace.selectHyperslab(H5S_SELECT_SET, count, off);
    // WK: the dataset is a double array with (re, im) interleaved and is read
    // straight into the complex array: std::complex is two consecutive doubles.
    evc_DataSet.read(unkg_raw, H5::PredType::NATIVE_DOUBLE, mem, evc_DataSpace);
  }

  // QE stores a band's components back to back inside its evc row, so a
  // row-major (nbnd, npol, ng) view lands exactly on that layout with no
  // copying. This is an implicit contract with the file format: if QE ever
  // interleaved the components instead, this view would be silently wrong.
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn> unkg(unkg_raw, nbnd, npol, ng);
  // sum_G |u_nk(G)|^2 = 1 for every band
  for (size_t ibnd = 0; ibnd < nbnd; ibnd++) {
    double norm_g = 0.0;
    for (size_t ipol = 0; ipol < npol; ipol++)
      for (size_t ig = 0; ig < ng; ig++)
        norm_g += std::norm(unkg(ibnd, ipol, ig));
    assert(std::abs(norm_g - 1.0) < bkt::phys::TOL6 && "u_nk(G) not normalized");
    (void)norm_g;
  }

  H5::DataSet gvecs_DataSet = file.openDataSet("MillerIndices");
  H5::DataSpace gvecs_DataSpace = gvecs_DataSet.getSpace();
  hsize_t gvecs_dims[2];
  if (gvecs_DataSpace.getSimpleExtentNdims() != 2)
    throw std::runtime_error(wfc_file + ": expected MillerIndices to be a 2D dataset");
  gvecs_DataSpace.getSimpleExtentDims(gvecs_dims);
  if (gvecs_dims[0] != hsize_t(ng) || gvecs_dims[1] != 3)
    throw std::runtime_error(wfc_file + ": MillerIndices is not (ng, 3)");
  gvecs_DataSet.read(miller, H5::PredType::NATIVE_INT);
}

} // namespace bkt
