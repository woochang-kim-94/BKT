#include "bkt/math_utils.hpp"
#include <omp.h>
#include <iomanip>
#include <algorithm>
#include <execution>



namespace bkt {

// NOTE ON ALIGNMENT. These kernels are handed slices at multiples of nfft into
// a larger buffer -- form factor (k,v,c), wavefunction (k,band,pol) and so on.
// No buffer is allocated with SIMD alignment, and a slice could keep one only
// when nfft*sizeof(cplx) is a multiple of 64, i.e. when nfft is a multiple of 4.
// That is a property of the FFT grid, not of the code: 25*25*192 = 120000
// satisfies it, 45*45*135 = 273375 does not.
//
// These functions therefore must NOT promise alignment. std::assume_aligned is
// a promise, not a hint: break it and the compiler emits aligned vector loads
// and the process dies -- which it did, on the first grid with an odd point
// count. Unaligned loads cost almost nothing here; the loops are memory bound.

void conj_mul_to_tmp(const cplx* RESTRICT xi_q, 
                     const cplx* RESTRICT xi_k,
                     cplx* RESTRICT tmp, 
                     size_t ng) noexcept{
  
  #pragma omp simd
  for (size_t i = 0; i < ng; ++i) {
    const double ar = xi_q[i].real(), ai = xi_q[i].imag();
    const double br = xi_k[i].real(), bi = xi_k[i].imag();
    tmp[i] = cplx(ar*br + ai*bi, -ai*br + ar*bi); // conj(a)*b
    //tmp[i] = std::conj(xi_q[i]) * xi_k[i];
  }
}

void conj_mul_acc_to_tmp(const cplx* RESTRICT xi_q,
                         const cplx* RESTRICT xi_k,
                         cplx* RESTRICT tmp,
                         size_t ng) noexcept{

  #pragma omp simd
  for (size_t i = 0; i < ng; ++i) {
    const double ar = xi_q[i].real(), ai = xi_q[i].imag();
    const double br = xi_k[i].real(), bi = xi_k[i].imag();
    tmp[i] += cplx(ar*br + ai*bi, -ai*br + ar*bi); // += conj(a)*b
  }
}

cplx kexx_elem(const cplx* RESTRICT ltmp,
               const cplx* RESTRICT rtmp,
               const double* RESTRICT vqg,
               double scale,
               size_t ng) noexcept {
  // all arrays are alinged            
  double sr = 0.0, si = 0.0;

  #pragma omp simd reduction(+:sr,si)
  for (size_t i = 0; i < ng; ++i) {
    const double w  = scale * vqg[i];
    const double ar = ltmp[i].real();
    const double ai = ltmp[i].imag();
    const double br = rtmp[i].real();
    const double bi = rtmp[i].imag();
    // (ar + i ai) * (br + i bi) = (ar*br - ai*bi) + i (ar*bi + ai*br)
    sr += w * (ar*br - ai*bi);
    si += w * (ar*bi + ai*br);
    //sum += scale * ltmp[i] * rtmp[i] * vqg[i];
  }
  return cplx(sr, si);
}


cplx contract_conjl(const cplx* RESTRICT m1,
                    const cplx* RESTRICT m2,
                    const double* RESTRICT vg,
                    double scale,
                    size_t ng) noexcept {
  double sr = 0.0, si = 0.0;

  #pragma omp simd reduction(+:sr,si)
  for (size_t i = 0; i < ng; ++i) {
    const double w  = scale * vg[i];
    const double ar = m1[i].real(), ai = m1[i].imag();
    const double br = m2[i].real(), bi = m2[i].imag();
    // conj(a)*b = (ar - i ai)(br + i bi)
    sr += w * (ar*br + ai*bi);
    si += w * (ar*bi - ai*br);
  }
  return cplx(sr, si);
}

// --- BSE driver primitives ------------------------------------------------

void gather_idx(const cplx* RESTRICT box, const size_t* RESTRICT idx,
                size_t n, cplx* RESTRICT out) noexcept {
  for (size_t j = 0; j < n; ++j) out[j] = box[idx[j]];
}
void gather_idx(const double* RESTRICT box, const size_t* RESTRICT idx,
                size_t n, double* RESTRICT out) noexcept {
  for (size_t j = 0; j < n; ++j) out[j] = box[idx[j]];
}

void scatter_idx(const cplx* RESTRICT in, const size_t* RESTRICT idx,
                 size_t n, cplx* RESTRICT box) noexcept {
  for (size_t j = 0; j < n; ++j) box[idx[j]] = in[j];
}

void conj_mul_real(const cplx* RESTRICT a, const double* RESTRICT w,
                   cplx* RESTRICT out, size_t n) noexcept {
  for (size_t j = 0; j < n; ++j) out[j] = std::conj(a[j]) * w[j];
}

void vcoul_box(const double* RESTRICT gvecs_bohr, size_t ng, const VcoulAt& v_at,
               double* RESTRICT vqg) noexcept {
  for (size_t ig = 0; ig < ng; ++ig)
    vqg[ig] = v_at(gvecs_bohr[3*ig + 0], gvecs_bohr[3*ig + 1], gvecs_bohr[3*ig + 2], ig);
}

void scale_vec(const cplx* RESTRICT a, cplx s, cplx* RESTRICT out, size_t n) noexcept {
  for (size_t j = 0; j < n; ++j) out[j] = a[j] * s;
}

void scale_inplace(cplx* RESTRICT a, double s, size_t n) noexcept {
  for (size_t j = 0; j < n; ++j) a[j] *= s;
}

void phase_table(int g, size_t n, cplx* RESTRICT p) noexcept {
  for (size_t i = 0; i < n; ++i) {
    const double a = -2.0 * bkt::phys::PI * double(g) * double(i) / double(n);
    p[i] = cplx(std::cos(a), std::sin(a));
  }
}

void phase_apply(cplx* RESTRICT m, const cplx* RESTRICT p1,
                 const cplx* RESTRICT p2, const cplx* RESTRICT p3,
                 size_t nr1, size_t nr2, size_t nr3) noexcept {
  for (size_t i = 0; i < nr1; ++i)
    for (size_t j = 0; j < nr2; ++j) {
      const cplx pij = p1[i] * p2[j];
      cplx* row = m + (i*nr2 + j)*nr3;
      for (size_t kk = 0; kk < nr3; ++kk) row[kk] *= pij * p3[kk];
    }
}

void spmv_csr(const size_t* RESTRICT rowptr, const size_t* RESTRICT cols,
              const cplx* RESTRICT vals, const cplx* RESTRICT x,
              cplx* RESTRICT y, size_t nrow) noexcept {
  for (size_t r = 0; r < nrow; ++r) {
    cplx s(0, 0);
    for (size_t k = rowptr[r]; k < rowptr[r+1]; ++k) s += vals[k] * x[cols[k]];
    y[r] = s;
  }
}

cplx cdotu(const cplx* RESTRICT a, const cplx* RESTRICT b, size_t n) noexcept {
  cplx s(0, 0);
  for (size_t j = 0; j < n; ++j) s += a[j] * b[j];
  return s;
}

cplx cdotu_gather(const cplx* RESTRICT a, const size_t* RESTRICT idx,
                  const cplx* RESTRICT b, size_t nrow) noexcept {
  cplx s(0, 0);
  for (size_t r = 0; r < nrow; ++r) s += a[idx[r]] * b[r];
  return s;
}

void region_sums(const cplx* RESTRICT a, const size_t* RESTRICT idx,
                 const cplx* RESTRICT t, const cplx* RESTRICT tch,
                 size_t nrow, size_t rh,
                 cplx& wing, cplx& body) noexcept {
  cplx w(0, 0), b(0, 0);
  for (size_t r = 0; r < nrow; ++r) {
    if (r == rh) continue;
    w += a[idx[r]] * tch[r];
    b += a[idx[r]] * (t[r] - tch[r]);
  }
  wing += w;
  body += b;
}


// --- batched forms: the per-element primitives, in the same order ---------

void cdotu_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                 const cplx* RESTRICT B, size_t ldb, size_t nb,
                 size_t n, cplx* RESTRICT out) noexcept {
  for (size_t a = 0; a < na; ++a)
    for (size_t b = 0; b < nb; ++b)
      out[a*nb + b] = cdotu(A + a*lda, B + b*ldb, n);
}

void cdotu_gather_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                        const size_t* RESTRICT idx,
                        const cplx* RESTRICT B, size_t ldb, size_t nb,
                        size_t nrow, cplx* RESTRICT out) noexcept {
  for (size_t a = 0; a < na; ++a)
    for (size_t b = 0; b < nb; ++b)
      out[a*nb + b] = cdotu_gather(A + a*lda, idx, B + b*ldb, nrow);
}

void region_sums_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                       const size_t* RESTRICT idx,
                       const cplx* RESTRICT T, const cplx* RESTRICT T0, size_t ldt, size_t nb,
                       size_t nrow, size_t rh,
                       cplx* RESTRICT wing, cplx* RESTRICT body) noexcept {
  for (size_t a = 0; a < na; ++a)
    for (size_t b = 0; b < nb; ++b) {
      cplx w(0, 0), bd(0, 0);
      region_sums(A + a*lda, idx, T + b*ldt, T0 + b*ldt, nrow, rh, w, bd);
      wing[a*nb + b] = w;
      body[a*nb + b] = bd;
    }
}

void contract_conjl_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                          const cplx* RESTRICT B, size_t ldb, size_t nb,
                          const double* RESTRICT v, double scale,
                          size_t n, cplx* RESTRICT out) noexcept {
  for (size_t a = 0; a < na; ++a)
    for (size_t b = 0; b < nb; ++b)
      out[a*nb + b] = contract_conjl(A + a*lda, B + b*ldb, v, scale, n);
}

} // namespace bkt
