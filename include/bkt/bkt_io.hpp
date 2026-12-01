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


/**
 * @brief Write the BSE exchange kernel to HDF5, with its axis order recorded.
 *
 * Kx(k1, k2, v, c, v', c'), Hartree. The axis order and units are written as
 * attributes rather than left implicit: this session was spent reverse
 * engineering exactly that for bsemat.h5 and kernel.h5, and a file that does
 * not describe itself invites the same again.
 */
inline void write_kx(const std::string& path,
                     const cplx* Kx_raw,
                     hsize_t nk, hsize_t nv, hsize_t nc,
                     hsize_t val_min, hsize_t cond_min,
                     double bare_coulomb_cutoff)
{
  const hsize_t dims[7] = {nk, nk, nv, nc, nv, nc, 2}; // trailing 2 = Re, Im

  H5::H5File   file(path, H5F_ACC_TRUNC);
  H5::DataSpace space(7, dims);
  H5::DataSet   dset = file.createDataSet("Kx",
                          H5::PredType::NATIVE_DOUBLE, space);
  const double* buf = reinterpret_cast<const double*>(Kx_raw);
  dset.write(buf, H5::PredType::NATIVE_DOUBLE);

  auto str_attr = [&](const char* name, const std::string& v) {
    H5::StrType st(H5::PredType::C_S1, v.size() + 1);
    H5::DataSpace sc(H5S_SCALAR);
    dset.createAttribute(name, st, sc).write(st, v.c_str());
  };
  auto int_attr = [&](const char* name, long long v) {
    H5::DataSpace sc(H5S_SCALAR);
    dset.createAttribute(name, H5::PredType::NATIVE_LLONG, sc)
        .write(H5::PredType::NATIVE_LLONG, &v);
  };
  auto dbl_attr = [&](const char* name, double v) {
    H5::DataSpace sc(H5S_SCALAR);
    dset.createAttribute(name, H5::PredType::NATIVE_DOUBLE, sc)
        .write(H5::PredType::NATIVE_DOUBLE, &v);
  };

  str_attr("axes",  "k1, k2, v, c, vp, cp, reim");
  str_attr("units", "Hartree");
  str_attr("formula",
           "Kx(k1,k2,v,c,vp,cp) = (1/vol) sum_G conj(M_vc(k1,G)) vbar(G) M_vpcp(k2,G)"
           "; vbar(G=0) = 0; q = 0");
  // 1-based, matching the input file, so the window can be recovered later.
  int_attr("val_band_min",  (long long)val_min);
  int_attr("cond_band_min", (long long)cond_min);
  dbl_attr("bare_coulomb_cutoff_ry", bare_coulomb_cutoff);
}


/** Write the BSE direct kernel: three (G,G') regions plus their sum. */
inline void write_kd(const std::string& path,
                     const cplx* head, const cplx* wing, const cplx* body, const cplx* total,
                     hsize_t nk, hsize_t nv, hsize_t nc,
                     hsize_t val_min, hsize_t cond_min, double bare_coulomb_cutoff,
                     const std::string& q0_wing)
{
  const hsize_t dims[7] = {nk, nk, nv, nc, nv, nc, 2};
  H5::H5File file(path, H5F_ACC_TRUNC);
  H5::DataSpace space(7, dims);

  auto put = [&](const char* name, const cplx* p) {
    H5::DataSet d = file.createDataSet(name, H5::PredType::NATIVE_DOUBLE, space);
    d.write(reinterpret_cast<const double*>(p), H5::PredType::NATIVE_DOUBLE);
    return d;
  };
  put("Kd_head", head); put("Kd_wing", wing); put("Kd_body", body);
  H5::DataSet d = put("Kd", total);

  auto str_attr = [&](const char* n, const std::string& v) {
    H5::StrType st(H5::PredType::C_S1, v.size() + 1);
    H5::DataSpace sc(H5S_SCALAR);
    d.createAttribute(n, st, sc).write(st, v.c_str());
  };
  auto int_attr = [&](const char* n, long long v) {
    H5::DataSpace sc(H5S_SCALAR);
    d.createAttribute(n, H5::PredType::NATIVE_LLONG, sc).write(H5::PredType::NATIVE_LLONG, &v);
  };
  auto dbl_attr = [&](const char* n, double v) {
    H5::DataSpace sc(H5S_SCALAR);
    d.createAttribute(n, H5::PredType::NATIVE_DOUBLE, sc).write(H5::PredType::NATIVE_DOUBLE, &v);
  };
  str_attr("axes",  "k1, k2, v, c, vp, cp, reim");
  str_attr("units", "Hartree");
  str_attr("formula",
           "Kd(k1,k2,v,c,vp,cp) = (1/vol) sum_{G,Gp} conj(M_vvp(Gp)) W(G,Gp) M_ccp(G)"
           "; W = v delta + (eps^-1 - delta) v; q = k1 - k2; Kd = Kd_head + Kd_wing + Kd_body");
  str_attr("regions",
           "head: G = Gp = 0; wing: exactly one of G, Gp is 0; body: neither. "
           "These are BKT's own regions with the true W. BerkeleyGW stores head with "
           "the Coulomb factored out (1.0) and, for icutv=0, wing scaled by |q|.");
  int_attr("val_band_min",  (long long)val_min);
  int_attr("cond_band_min", (long long)cond_min);
  dbl_attr("bare_coulomb_cutoff_ry", bare_coulomb_cutoff);
  str_attr("q0_wing", q0_wing);
}

} // namespace bkt