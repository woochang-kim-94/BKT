#include <H5Cpp.h>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "bkt/epsinv.hpp"
#include "bkt/constants.hpp"
#include "bkt/vcoul_generator.hpp"

namespace {


std::vector<hsize_t> dims_of(const H5::DataSet& d) {
  H5::DataSpace s = d.getSpace();
  std::vector<hsize_t> dd(size_t(s.getSimpleExtentNdims()));
  s.getSimpleExtentDims(dd.data());
  return dd;
}

template <class T>
std::vector<T> read_vec(H5::H5File& f, const std::string& p, const H5::PredType& t) {
  H5::DataSet d = f.openDataSet(p);
  auto dd = dims_of(d);
  size_t n = 1; for (auto x : dd) n *= size_t(x);
  std::vector<T> v(n);
  d.read(v.data(), t);
  return v;
}

long long read_ll(H5::H5File& f, const char* p) {
  long long v{}; f.openDataSet(p).read(&v, H5::PredType::NATIVE_LLONG); return v;
}

} // namespace

namespace bkt {

size_t EpsInvIndex::find_q(const std::array<double,3>& qc, int G0[3]) const {
  for (size_t i = 0; i < q.size(); ++i) {
    double d[3];
    bool hit = true;
    for (int j = 0; j < 3 && hit; ++j) {
      d[j] = qc[size_t(j)] - q[i].q[size_t(j)];
      if (std::abs(d[j] - std::round(d[j])) > bkt::phys::TOL6) hit = false;
    }
    if (hit) {
      for (int j = 0; j < 3; ++j) G0[j] = int(std::lround(d[j]));
      return i;
    }
  }
  return q.size();
}

EpsInvIndex read_epsinv_index(const std::string& path,
                           const std::array<size_t,3>& FFTgrid,
                           const Lattice& latt,
                           Trunc trunc,
                           bool verbose)
{
  H5::H5File f(path, H5F_ACC_RDONLY);
  EpsInvIndex w;

  const long long ver = read_ll(f, "header/version");
  if (ver != 1)
    throw std::runtime_error(path + ": unsupported format version " + std::to_string(ver));

  auto fg = read_vec<long long>(f, "header/FFTgrid", H5::PredType::NATIVE_LLONG);
  for (int j = 0; j < 3; ++j) w.FFTgrid[size_t(j)] = size_t(fg[size_t(j)]);
  if (w.FFTgrid != FFTgrid)
    throw std::runtime_error(path + ": built on FFT grid (" +
      std::to_string(fg[0]) + "," + std::to_string(fg[1]) + "," + std::to_string(fg[2]) +
      ") but BKT is using (" + std::to_string(FFTgrid[0]) + "," + std::to_string(FFTgrid[1]) +
      "," + std::to_string(FFTgrid[2]) + "). Every row and column offset in the file "
      "would address the wrong G-vector. Re-run tools/fold_epsmat.py with this input.");

  // The file's indices only mean anything on the lattice it was folded for.
  // Nothing downstream can detect a mismatch, so it is checked once, here.
  auto av = read_vec<double>(f, "header/avec_sc", H5::PredType::NATIVE_DOUBLE);
  double worst = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      w.avec[size_t(i)][size_t(j)] = av[size_t(i*3+j)];
      worst = std::max(worst, std::abs(av[size_t(i*3+j)] - latt.avec[size_t(i)][size_t(j)]));
    }
  if (worst > 1e-6 * std::cbrt(std::abs(latt.vol)))
    throw std::runtime_error(path + ": the lattice in the file differs from BKT's by " +
      std::to_string(worst) + " Bohr. The file was folded for a different cell.");

  // The screening was built with one truncation; v must be built with the same.
  // Nothing downstream can notice a mismatch -- both give smooth, plausible
  // numbers -- so it is refused here.
  {
    const int file_icutv = int(read_ll(f, "header/icutv"));
    const int want = int(trunc);
    if (file_icutv != want)
      throw std::runtime_error(path + ": screening was computed with icutv = " +
        std::to_string(file_icutv) + " but the input asks for truncation giving icutv = " +
        std::to_string(want) + ". Truncating v while eps^-1 came from an untruncated "
        "run (or the reverse) is silently wrong.");
  }
  // Added when the q=0 average landed; a file written before that lacks it.
  // Say so, rather than letting an HDF5 "object doesn't exist" escape.
  if (!H5Lexists(f.getId(), "header/q0len", H5P_DEFAULT))
    throw std::runtime_error(path + ": no header/q0len. This file predates the q=0 "
      "Brillouin-zone average; regenerate it with the current tools/fold_epsmat.py.");
  { double t{}; f.openDataSet("header/q0len").read(&t, H5::PredType::NATIVE_DOUBLE); w.q0len = t; }
  w.detM = long(read_ll(f, "header/detM"));
  const size_t nq = size_t(read_ll(f, "header/nq"));
  auto qpts  = read_vec<double>(f, "qpoints/qpts", H5::PredType::NATIVE_DOUBLE);
  auto is_q0 = read_vec<long long>(f, "qpoints/is_q0", H5::PredType::NATIVE_LLONG);

  // Only q, is_q0 and the matrix SHAPES are read here -- the shapes from
  // dataset dims, without touching the values. The matrices stream one block
  // at a time through read_epsinv_block.
  w.q.resize(nq);
  w.nrow_hint.resize(nq);
  w.nnz_hint.resize(nq);
  size_t nnz_tot = 0;
  for (size_t iq = 0; iq < nq; ++iq) {
    EpsInvBlock& b = w.q[iq];
    for (int j = 0; j < 3; ++j) b.q[size_t(j)] = qpts[iq*3 + size_t(j)];
    b.is_q0 = is_q0[iq] != 0;
    const std::string g = "mats/q" + std::to_string(iq) + "/";
    w.nrow_hint[iq] = size_t(dims_of(f.openDataSet(g + "rows"))[0]);
    w.nnz_hint[iq]  = size_t(dims_of(f.openDataSet(g + "cols"))[0]);
    nnz_tot += w.nnz_hint[iq];
  }

  if (verbose) {
    std::cout << "     W: " << nq << " q-points, " << nnz_tot << " stored elements"
              << ", streamed one block at a time";
    if (w.detM != 1) std::cout << ", folded from a cell " << w.detM << "x smaller";
    std::cout << "\n";
    std::printf("     W: q0 has %zu rows, %zu nonzeros, fill %.2f%%\n",
                w.nrow_hint[0], w.nnz_hint[0],
                100.0 * double(w.nnz_hint[0]) / (double(w.nrow_hint[0])*double(w.nrow_hint[0])));
  }
  return w;
}

EpsInvBlock read_epsinv_block(const std::string& path,
                   const EpsInvIndex& w,
                   size_t iq,
                   const Lattice& latt)
{
  H5::H5File f(path, H5F_ACC_RDONLY);
  const auto& FFTgrid = w.FFTgrid;
  const size_t nfft = FFTgrid[0] * FFTgrid[1] * FFTgrid[2];

  EpsInvBlock b;
  b.q = w.q[iq].q;
  b.is_q0 = w.q[iq].is_q0;
  {
    const std::string g = "mats/q" + std::to_string(iq) + "/";
    auto rows   = read_vec<long long>(f, g + "rows",   H5::PredType::NATIVE_LLONG);
    auto rowptr = read_vec<long long>(f, g + "rowptr", H5::PredType::NATIVE_LLONG);
    auto cols   = read_vec<long long>(f, g + "cols",   H5::PredType::NATIVE_LLONG);
    auto vals   = read_vec<double>   (f, g + "vals",   H5::PredType::NATIVE_DOUBLE);

    b.rows.assign(rows.begin(), rows.end());
    b.rowptr.assign(rowptr.begin(), rowptr.end());
    b.cols.assign(cols.begin(), cols.end());
    b.vals.resize(cols.size());
    for (size_t k = 0; k < cols.size(); ++k)
      b.vals[k] = cplx(vals[2*k], vals[2*k + 1]);
  }

  if (b.rowptr.size() != b.nrow() + 1 || b.rowptr.back() != b.nnz())
    throw std::runtime_error(path + ": inconsistent CSR at q" + std::to_string(iq));
  for (size_t k = 0; k < b.cols.size(); ++k)
    if (b.cols[k] >= nfft) throw std::runtime_error(path + ": column offset outside the FFT box");
  for (size_t r = 0; r < b.nrow(); ++r)
    if (b.rows[r] >= nfft) throw std::runtime_error(path + ": row offset outside the FFT box");

  // Locate the head -- the stored G minimising |q + G| -- then pull out its
  // column. Head and wing are defined by those, and finding them per pair
  // would cost O(nnz) each time. See EpsInvBlock::head for why it is not G = 0.
  if (b.nrow() == 0)
    throw std::runtime_error(path + ": q" + std::to_string(iq) + " has no stored rows");
  b.rowh = 0;
  double best = std::numeric_limits<double>::max();
  for (size_t r = 0; r < b.nrow(); ++r) {
    // FFT offset -> Miller index, on the branch (-N/2, N/2].
    size_t o = b.rows[r];
    long m[3];
    m[2] = long(o % FFTgrid[2]); o /= FFTgrid[2];
    m[1] = long(o % FFTgrid[1]); o /= FFTgrid[1];
    m[0] = long(o);
    for (int j = 0; j < 3; ++j)
      if (2 * m[j] > long(FFTgrid[size_t(j)])) m[j] -= long(FFTgrid[size_t(j)]);
    double c[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < 3; ++j)
      for (int a = 0; a < 3; ++a)
        c[a] += (b.q[size_t(j)] + double(m[j])) * latt.bvec[size_t(j)][size_t(a)];
    const double n2 = c[0]*c[0] + c[1]*c[1] + c[2]*c[2];
    // Strictly-less, so among exact ties (which occur on the zone boundary,
    // where |q+G| is degenerate) the smallest FFT offset wins: `rows` is
    // ascending, so this is deterministic and build independent.
    if (n2 < best) { best = n2; b.rowh = r; }
  }
  b.head = b.rows[b.rowh];
  if (b.is_q0 && b.head != 0)
    throw std::runtime_error(path + ": q" + std::to_string(iq) +
      " is flagged is_q0 but its nearest G is not G = 0; the q=0 divergence "
      "treatment would be applied at a finite wavevector.");

  b.colh.assign(b.nrow(), cplx(0.0, 0.0));
  for (size_t r = 0; r < b.nrow(); ++r)
    for (size_t k = b.rowptr[r]; k < b.rowptr[r+1]; ++k)
      if (b.cols[k] == b.head) { b.colh[r] = b.vals[k]; break; }

  return b;
}

} // namespace bkt
