#include <H5Cpp.h>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include "bkt/epsmat.hpp"
#include "bkt/constants.hpp"

namespace {


std::vector<hsize_t> dims_of(const H5::DataSet& d) {
  H5::DataSpace s = d.getSpace();
  std::vector<hsize_t> dd(s.getSimpleExtentNdims());
  s.getSimpleExtentDims(dd.data());
  return dd;
}

int    read_int   (H5::H5File& f, const char* p) { int v{};    f.openDataSet(p).read(&v, H5::PredType::NATIVE_INT);    return v; }
double read_double(H5::H5File& f, const char* p) { double v{}; f.openDataSet(p).read(&v, H5::PredType::NATIVE_DOUBLE); return v; }

template <class T>
std::vector<T> read_vec(H5::H5File& f, const char* p, const H5::PredType& t) {
  H5::DataSet d = f.openDataSet(p);
  auto dd = dims_of(d);
  size_t n = 1; for (auto x : dd) n *= size_t(x);
  std::vector<T> v(n);
  d.read(v.data(), t);
  return v;
}

inline size_t wrap_index(int m, size_t N) {
  int r = m % int(N);
  if (r < 0) r += int(N);
  return size_t(r);
}

/** One epsmat-family file, read and mapped onto BKT's FFT box. */
struct OneFile {
  size_t nq{}, nmtx_max{}, ng{};
  double ecuts{}; int icutv{};
  std::vector<int> nmtx, gind_eps2rho, components;
  std::vector<double> qpts, vcoul, bdot;
  std::vector<double> matrix;   // (nq, nmatrix, nfreq, col, row, 2)
};

OneFile load(const std::string& path, const std::array<size_t,3>& FFTgrid) {
  H5::H5File f(path, H5F_ACC_RDONLY);
  OneFile o;

  const int matrix_type = read_int(f, "eps_header/params/matrix_type");
  if (matrix_type != 0) {
    throw std::runtime_error(path + ": matrix_type = " + std::to_string(matrix_type) +
      ", expected 0 (inverse dielectric matrix). BKT assumes the UNSYMMETRISED "
      "eps^-1, so that v attaches to the column index.");
  }
  const int nfreq = read_int(f, "eps_header/freqs/nfreq");
  if (nfreq != 1) {
    throw std::runtime_error(path + ": nfreq = " + std::to_string(nfreq) +
      ", expected 1. Only static screening is implemented.");
  }

  // The FFT box the file was built on must be the one BKT is using, or every
  // G-vector offset below is silently wrong.
  auto fg = read_vec<int>(f, "mf_header/gspace/FFTgrid", H5::PredType::NATIVE_INT);
  if (size_t(fg[0]) != FFTgrid[0] || size_t(fg[1]) != FFTgrid[1] || size_t(fg[2]) != FFTgrid[2]) {
    throw std::runtime_error(path + ": FFT grid (" + std::to_string(fg[0]) + "," +
      std::to_string(fg[1]) + "," + std::to_string(fg[2]) + ") does not match the input "
      "nr1/nr2/nr3 (" + std::to_string(FFTgrid[0]) + "," + std::to_string(FFTgrid[1]) + "," +
      std::to_string(FFTgrid[2]) + "). Take the grid from the QE output.");
  }

  o.nq       = size_t(read_int(f, "eps_header/qpoints/nq"));
  o.nmtx_max = size_t(read_int(f, "eps_header/gspace/nmtx_max"));
  o.ng       = size_t(read_int(f, "mf_header/gspace/ng"));
  o.ecuts    = read_double(f, "eps_header/params/ecuts");
  o.icutv    = read_int(f, "eps_header/params/icutv");

  o.nmtx         = read_vec<int>   (f, "eps_header/gspace/nmtx",         H5::PredType::NATIVE_INT);
  o.gind_eps2rho = read_vec<int>   (f, "eps_header/gspace/gind_eps2rho", H5::PredType::NATIVE_INT);
  o.vcoul        = read_vec<double>(f, "eps_header/gspace/vcoul",        H5::PredType::NATIVE_DOUBLE);
  o.qpts         = read_vec<double>(f, "eps_header/qpoints/qpts",        H5::PredType::NATIVE_DOUBLE);
  o.components   = read_vec<int>   (f, "mf_header/gspace/components",    H5::PredType::NATIVE_INT);
  o.bdot         = read_vec<double>(f, "mf_header/crystal/bdot",         H5::PredType::NATIVE_DOUBLE);
  o.matrix       = read_vec<double>(f, "mats/matrix",                    H5::PredType::NATIVE_DOUBLE);
  return o;
}

/** Reconstruct |q+G|^2 in Ry from the index chain, for one q. */
double q_plus_g_sq(const OneFile& o, size_t iq, size_t ie) {
  const int irho = o.gind_eps2rho[iq * o.ng + ie] - 1;      // 1-based in the file
  double qg[3];
  for (int j = 0; j < 3; ++j)
    qg[j] = o.qpts[iq * 3 + j] + double(o.components[size_t(irho) * 3 + j]);
  double s = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      s += qg[a] * o.bdot[a * 3 + b] * qg[b];
  return s;
}

} // namespace

namespace bkt {

size_t EpsMat::find_q(const std::array<double,3>& qc) const {
  for (size_t iq = 0; iq < nq; ++iq) {
    bool hit = true;
    for (int j = 0; j < 3 && hit; ++j) {
      const double d = qc[j] - qpts[iq][j];
      if (std::abs(d - std::round(d)) > bkt::phys::TOL6) hit = false;   // equal mod G
    }
    if (hit) return iq;
  }
  return nq;
}

EpsMat read_epsmat(const std::string& eps_path,
                   const std::string& eps0_path,
                   const std::array<size_t,3>& FFTgrid,
                   bool verbose)
{
  std::vector<OneFile> files;
  std::vector<char> from_q0;
  files.push_back(load(eps_path, FFTgrid));
  for (size_t i = 0; i < files.back().nq; ++i) from_q0.push_back(0);
  if (!eps0_path.empty()) {
    files.push_back(load(eps0_path, FFTgrid));
    for (size_t i = 0; i < files.back().nq; ++i) from_q0.push_back(1);
  }

  EpsMat e;
  e.nq = 0;
  e.nmtx_max = 0;
  for (const auto& o : files) { e.nq += o.nq; e.nmtx_max = std::max(e.nmtx_max, o.nmtx_max); }
  e.ecuts = files.front().ecuts;
  e.icutv = files.front().icutv;
  e.is_q0 = from_q0;
  e.nmtx.reserve(e.nq);
  e.qpts.reserve(e.nq);
  e.eps_inv.assign(e.nq * e.nmtx_max * e.nmtx_max, cplx(0.0, 0.0));
  e.g_eps2fft.assign(e.nq * e.nmtx_max, 0);
  e.g_miller.assign(e.nq * e.nmtx_max * 3, 0);

  const size_t nfft = FFTgrid[0] * FFTgrid[1] * FFTgrid[2];
  size_t iq_out = 0;
  double worst_vcoul = 0.0;

  for (size_t ifile = 0; ifile < files.size(); ++ifile) {
    const OneFile& o = files[ifile];
    const bool q0 = (from_q0[iq_out] != 0);
    for (size_t iq = 0; iq < o.nq; ++iq, ++iq_out) {
      const size_t n = size_t(o.nmtx[iq]);
      e.nmtx.push_back(n);
      // The q0 entry is stored at the shifted q in the file; BKT addresses it
      // as q = 0, which is the momentum transfer the kernel actually needs.
      e.qpts.push_back(q0 ? std::array<double,3>{0.0, 0.0, 0.0}
                          : std::array<double,3>{o.qpts[iq*3+0], o.qpts[iq*3+1], o.qpts[iq*3+2]});

      // --- G-map, and the self-check of the whole index chain -------------
      for (size_t ie = 0; ie < n; ++ie) {
        const int irho = o.gind_eps2rho[iq * o.ng + ie] - 1;
        if (irho < 0 || size_t(irho) >= o.ng)
          throw std::runtime_error("gind_eps2rho out of range; file is inconsistent");
        const int h = o.components[size_t(irho)*3 + 0];
        const int k = o.components[size_t(irho)*3 + 1];
        const int l = o.components[size_t(irho)*3 + 2];
        e.g_miller[(iq_out * e.nmtx_max + ie)*3 + 0] = h;
        e.g_miller[(iq_out * e.nmtx_max + ie)*3 + 1] = k;
        e.g_miller[(iq_out * e.nmtx_max + ie)*3 + 2] = l;
        e.g_eps2fft[iq_out * e.nmtx_max + ie] =
            wrap_index(h, FFTgrid[0]) * FFTgrid[1] * FFTgrid[2]
          + wrap_index(k, FFTgrid[1]) * FFTgrid[2]
          + wrap_index(l, FFTgrid[2]);

        // The file stores vcoul = 8 pi / |q+G|^2 (Ry). Rebuilding |q+G|^2 from
        // the index chain and comparing is a complete test of the mapping.
        const double k2 = q_plus_g_sq(o, iq, ie);
        const double vs = o.vcoul[iq * o.nmtx_max + ie];
        if (k2 > bkt::phys::TOL6 && std::abs(vs) > 0.0) {
          const double rel = std::abs(vs - 8.0 * bkt::phys::PI / k2) / std::abs(vs);
          worst_vcoul = std::max(worst_vcoul, rel);
        }
      }

      // --- eps^-1, transposing out of the file's column-major-ish layout ---
      // file axes: (nq, nmatrix, nfreq, col, row, 2), all of nmatrix/nfreq = 1
      const size_t stride_q = size_t(o.nmtx_max) * size_t(o.nmtx_max) * 2;
      const double* m = o.matrix.data() + iq * stride_q;
      cplx* dst = e.eps_inv.data() + iq_out * e.nmtx_max * e.nmtx_max;
      for (size_t ig = 0; ig < n; ++ig) {
        for (size_t igp = 0; igp < n; ++igp) {
          const size_t src = (igp * o.nmtx_max + ig) * 2;     // [col][row]
          dst[ig * e.nmtx_max + igp] = cplx(m[src], m[src + 1]);
        }
      }
    }
  }

  if (worst_vcoul > 1e-10) {
    throw std::runtime_error("epsmat G-index map failed its self-check: |q+G|^2 rebuilt from "
      "gind_eps2rho/components/bdot disagrees with the file's own vcoul by " +
      std::to_string(worst_vcoul) + " (relative). The mapping is wrong; do not trust any "
      "kernel built from it.");
  }

  if (verbose) {
    std::cout << "     epsmat: nq = " << e.nq
              << " (" << (eps0_path.empty() ? 0 : 1) << " from eps0mat)"
              << ", nmtx_max = " << e.nmtx_max
              << ", ecuts = " << e.ecuts << " Ry"
              << ", icutv = " << e.icutv << "\n";
    std::printf("     epsmat: G-index self-check passed, worst |q+G|^2 vs stored vcoul = %.3e (relative)\n",
                worst_vcoul);
    // eps^-1 is markedly asymmetric, so printing an off-diagonal pair is a
    // direct check that the file's row/column transpose was applied.
    {
      const cplx* m = e.eps(0);
      std::printf("     epsmat: q0 eps^-1(0,1) = %+.9f %+.9f i   eps^-1(1,0) = %+.9f %+.9f i\n",
                  m[0*e.nmtx_max + 1].real(), m[0*e.nmtx_max + 1].imag(),
                  m[1*e.nmtx_max + 0].real(), m[1*e.nmtx_max + 0].imag());
    }
    if (nfft == 0) std::cout << "";   // nfft is used only for the bound check below
  }
  for (size_t i = 0; i < e.g_eps2fft.size(); ++i)
    if (e.g_eps2fft[i] >= nfft)
      throw std::runtime_error("epsmat G-map produced an offset outside the FFT box");

  return e;
}

} // namespace bkt
