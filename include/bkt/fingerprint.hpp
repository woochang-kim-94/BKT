#pragma once
#include <H5Cpp.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "bkt/input.hpp"
#include "bkt/wfc_io.hpp"

namespace bkt {

/**
 * @brief Identity of a kernel calculation: a 64-bit hash of everything that
 *        decides its numbers, and of nothing else.
 *
 * In: the calculation, the cell, the FFT grid, the k-points, the band windows, the cutoff, the
 * truncation, the q = 0 treatment, the exciton momentum; per k-point the
 * number of G-vectors and a sample of u(G); the screening file's q-points,
 * shapes and a sample of its values. Out: the capacity knobs (cc_tile,
 * u_cache, k_cache), the rank count, the backend and the code version, none
 * of which may change a value.
 *
 * The data files are SAMPLED, not hashed whole (the first `nsample` numbers
 * of the first band at each k-point and of the first stored q): enough to
 * tell a regenerated or swapped file, not a proof that two files are equal.
 */
class Fingerprint {
public:
  void add(const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h_ ^= b[i]; h_ *= 1099511628211ULL; }   // FNV-1a
  }
  template<class T> void add(const T& v) { add(&v, sizeof(T)); }
  void add(const std::string& s) { add(s.data(), s.size()); add(s.size()); }
  uint64_t value() const { return h_; }
private:
  uint64_t h_{14695981039346656037ULL};
};

inline uint64_t fingerprint_kernel(const Config& cfg, bool with_screening, size_t nsample = 512) {
  Fingerprint f;
  f.add(cfg.calculation);
  for (const auto& a : cfg.avec) for (double x : a) f.add(x);
  for (size_t n : cfg.FFTgrid) f.add(n);
  f.add(cfg.npol);
  f.add(cfg.nk);
  for (size_t ik = 0; ik < cfg.nk; ++ik) for (double x : cfg.kpts_crys[ik]) f.add(x);
  f.add(cfg.val_bnd_min);  f.add(cfg.val_bnd_max);
  f.add(cfg.cond_bnd_min); f.add(cfg.cond_bnd_max);
  f.add(cfg.bare_coulomb_cutoff);
  f.add(cfg.truncation); f.add(cfg.q0_head); f.add(cfg.q0_wing);
  for (size_t n : cfg.kgrid) f.add(n);
  for (double x : cfg.exciton_Q) f.add(x);

  // wavefunctions: ng and the head of the first band of the window, per k-point
  std::vector<double> sample;
  for (size_t ik = 0; ik < cfg.nk; ++ik) {
    const size_t ng = read_ng(cfg.prefix, ik, cfg.band_offset, cfg.nbnd, cfg.npol);
    f.add(ng);
    H5::H5File file(wfc_path(cfg.prefix, ik), H5F_ACC_RDONLY);
    H5::DataSet evc = file.openDataSet("evc");
    H5::DataSpace space = evc.getSpace();
    const hsize_t n = std::min<hsize_t>(nsample, 2 * cfg.npol * ng);
    hsize_t off[2] = {hsize_t(cfg.band_offset), 0}, count[2] = {1, n};
    space.selectHyperslab(H5S_SELECT_SET, count, off);
    H5::DataSpace mem(2, count);
    sample.assign(size_t(n), 0.0);
    evc.read(sample.data(), H5::PredType::NATIVE_DOUBLE, mem, space);
    f.add(sample.data(), sample.size() * sizeof(double));
  }

  // screening: q-points, shapes, the head of the first block's values
  if (with_screening) {
    H5::H5File file(cfg.w_file, H5F_ACC_RDONLY);
    auto read_all = [&](const char* path, std::vector<double>& v) {
      H5::DataSet d = file.openDataSet(path);
      v.assign(size_t(d.getSpace().getSimpleExtentNpoints()), 0.0);
      d.read(v.data(), H5::PredType::NATIVE_DOUBLE);
    };
    std::vector<double> v;
    read_all("qpoints/qpts", v);   f.add(v.data(), v.size() * sizeof(double));
    read_all("qpoints/nnz", v);    f.add(v.data(), v.size() * sizeof(double));
    read_all("header/q0len", v);   f.add(v.data(), v.size() * sizeof(double));
    read_all("header/icutv", v);   f.add(v.data(), v.size() * sizeof(double));
    H5::DataSet vals = file.openDataSet("mats/q0/vals");
    H5::DataSpace space = vals.getSpace();
    hsize_t dims[2]; space.getSimpleExtentDims(dims);
    hsize_t off[2] = {0, 0}, count[2] = {std::min<hsize_t>(nsample / 2, dims[0]), 2};
    space.selectHyperslab(H5S_SELECT_SET, count, off);
    H5::DataSpace mem(2, count);
    sample.assign(size_t(count[0] * 2), 0.0);
    vals.read(sample.data(), H5::PredType::NATIVE_DOUBLE, mem, space);
    f.add(sample.data(), sample.size() * sizeof(double));
  }
  return f.value();
}

} // namespace bkt
