// Device definitions of the bkt primitives, compiled in place of
// math_utils.cpp under BKT_CUDA. Read it beside that file: the same functions
// in the same order, and each body is the CPU loop body handed to one of
// three parallel patterns (STYLE.md C.7),
//
//   parallel_for(n, body)                        for i < n:  body(i)
//   parallel_reduce(n, term)                     return sum_{i<n} term(i)
//   parallel_reduce_ab(na, nb, n, out, term)     out[a*nb + b] = sum_{j<n} term(a, b, j)
//
// The loop body is written in place as
//
//   [=] __device__ (size_t i) { ... }
//
// a function of the loop index that runs on the device; [=] lets it use the
// variables of the enclosing function. The patterns are Thrust calls
// (for_each, reduce, reduce_by_key); the CPU loops remain the reference.
#include "bkt/math_utils.hpp"
#include "bkt/dvec.hpp"
#include <cassert>
#include <thrust/complex.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace bkt {

// Device arithmetic is in thrust::complex. Same size and the same two-double
// layout as cplx; thrust::complex asks for 16-byte alignment, which every
// complex slice here has (device allocations are 256-aligned and every slice
// offset is a whole number of elements times a stride of whole elements).
// std::complex only guarantees 8.
using tc = thrust::complex<double>;
static_assert(sizeof(tc) == sizeof(cplx), "thrust::complex<double> must match std::complex<double> in size");

namespace {
using thrust::conj;

// dev(p): the same device array, seen as thrust::complex. A primitive takes
// its complex arrays as `name_in` and opens with `name = dev(name_in)`, so
// the loop body reads with the names of the CPU file.
inline tc*       dev(cplx* p)       { return reinterpret_cast<tc*>(p); }
inline const tc* dev(const cplx* p) { return reinterpret_cast<const tc*>(p); }
inline cplx to_cplx(tc z) { return cplx(z.real(), z.imag()); }

struct add { __host__ __device__ tc operator()(tc a, tc b) const { return a + b; } };

// counted<R>(f): the sequence f(0), f(1), ... of type R, computed on the fly
template<class R, class F>
thrust::transform_iterator<F, thrust::counting_iterator<size_t>, R, R> counted(F f) {
  return {thrust::counting_iterator<size_t>(0), f};
}

// --- the three patterns --------------------------------------------------

// for i < n:  body(i)
template<class F>
void parallel_for(size_t n, F body) {
  thrust::for_each_n(thrust::device, thrust::counting_iterator<size_t>(0), n, body);
}

// sum_{i<n} term(i)
template<class F>
cplx parallel_reduce(size_t n, F term) {
  auto t = counted<tc>(term);
  return to_cplx(thrust::reduce(thrust::device, t, t + n, tc(0,0), add{}));
}

// out[a*nb + b] = sum_{j<n} term(a, b, j), every (a, b) in one launch.
// The flat index i runs over (a, b, j) with j fastest; segment i / n is
// (a, b), and reduce_by_key sums each segment.
struct segment_of { size_t n; __host__ __device__ size_t operator()(size_t i) const { return i / n; } };
template<class F>
struct term_abj { F term; size_t nb, n;
  __device__ tc operator()(size_t i) const {
    const size_t j = i % n, ab = i / n, b = ab % nb, a = ab / nb;
    return term(a, b, j); } };
template<class F>
void parallel_reduce_ab(size_t na, size_t nb, size_t n, cplx* out, F term) {
  auto seg = counted<size_t>(segment_of{n});
  auto t   = counted<tc>(term_abj<F>{term, nb, n});
  thrust::reduce_by_key(thrust::device, seg, seg + na * nb * n, t, thrust::make_discard_iterator(), dev(out),
                        thrust::equal_to<size_t>(), add{});
}

// the row r of nonzero k:  rowptr[r] <= k < rowptr[r+1]
__device__ inline size_t row_of(const size_t* rowptr, size_t nrow, size_t k) {
  size_t lo = 0, hi = nrow;
  while (lo + 1 < hi) { const size_t mid = (lo + hi) / 2; if (rowptr[mid] <= k) lo = mid; else hi = mid; }
  return lo;
}
} // namespace


void conj_mul_to_tmp(const cplx* xi_q_in, const cplx* xi_k_in, cplx* tmp_in, size_t ng) noexcept {
  const tc *xi_q = dev(xi_q_in), *xi_k = dev(xi_k_in);
  tc *tmp = dev(tmp_in);
  parallel_for(ng, [=] __device__ (size_t i) { tmp[i] = conj(xi_q[i]) * xi_k[i]; });
}

void conj_mul_acc_to_tmp(const cplx* xi_q_in, const cplx* xi_k_in, cplx* tmp_in, size_t ng) noexcept {
  const tc *xi_q = dev(xi_q_in), *xi_k = dev(xi_k_in);
  tc *tmp = dev(tmp_in);
  parallel_for(ng, [=] __device__ (size_t i) { tmp[i] += conj(xi_q[i]) * xi_k[i]; });
}

cplx kexx_elem(const cplx* ltmp_in, const cplx* rtmp_in, const double* vqg, double scale, size_t ng) noexcept {
  const tc *ltmp = dev(ltmp_in), *rtmp = dev(rtmp_in);
  return parallel_reduce(ng, [=] __device__ (size_t i) { return (ltmp[i] * rtmp[i]) * (scale * vqg[i]); });
}

cplx contract_conjl(const cplx* m1_in, const cplx* m2_in, const double* vg, double scale, size_t ng) noexcept {
  const tc *m1 = dev(m1_in), *m2 = dev(m2_in);
  return parallel_reduce(ng, [=] __device__ (size_t i) { return (conj(m1[i]) * m2[i]) * (scale * vg[i]); });
}

// --- BSE driver primitives ------------------------------------------------

void gather_idx(const cplx* box, const size_t* idx, size_t n, cplx* out) noexcept {
  parallel_for(n, [=] __device__ (size_t j) { out[j] = box[idx[j]]; });
}
void gather_idx(const double* box, const size_t* idx, size_t n, double* out) noexcept {
  parallel_for(n, [=] __device__ (size_t j) { out[j] = box[idx[j]]; });
}

void scatter_idx(const cplx* in, const size_t* idx, size_t n, cplx* box) noexcept {
  parallel_for(n, [=] __device__ (size_t j) { box[idx[j]] = in[j]; });
}

void conj_mul_real(const cplx* a_in, const double* w, cplx* out_in, size_t n) noexcept {
  const tc *a = dev(a_in);
  tc *out = dev(out_in);
  parallel_for(n, [=] __device__ (size_t j) { out[j] = conj(a[j]) * w[j]; });
}

void vcoul_box(const double* gvecs_bohr, size_t ng, const VcoulAt& v_at, double* vqg) noexcept {
  parallel_for(ng, [=] __device__ (size_t ig) {
    vqg[ig] = v_at(gvecs_bohr[3*ig + 0], gvecs_bohr[3*ig + 1], gvecs_bohr[3*ig + 2], ig);
  });
}

void scale_vec(const cplx* a_in, cplx s_in, cplx* out_in, size_t n) noexcept {
  const tc *a = dev(a_in);
  const tc s(s_in.real(), s_in.imag());
  tc *out = dev(out_in);
  parallel_for(n, [=] __device__ (size_t j) { out[j] = a[j] * s; });
}

void scale_inplace(cplx* a_in, double s, size_t n) noexcept {
  tc *a = dev(a_in);
  parallel_for(n, [=] __device__ (size_t j) { a[j] *= s; });
}

void phase_table(int g, size_t n, cplx* p_in) noexcept {
  tc *p = dev(p_in);
  parallel_for(n, [=] __device__ (size_t i) {
    const double a = -2.0 * bkt::phys::PI * double(g) * double(i) / double(n);
    p[i] = tc(cos(a), sin(a));
  });
}

void phase_apply(cplx* m_in, const cplx* p1_in, const cplx* p2_in, const cplx* p3_in,
                 size_t nr1, size_t nr2, size_t nr3) noexcept {
  tc *m = dev(m_in);
  const tc *p1 = dev(p1_in), *p2 = dev(p2_in), *p3 = dev(p3_in);
  // the CPU's three nested loops as one flat index: idx = (i*nr2 + j)*nr3 + kk
  parallel_for(nr1 * nr2 * nr3, [=] __device__ (size_t idx) {
    const size_t kk = idx % nr3, j = (idx / nr3) % nr2, i = (idx / nr3) / nr2;
    m[idx] *= p1[i] * p2[j] * p3[kk];
  });
}

// y[r] = sum_{k in row r} vals[k] * x[cols[k]]
// The one primitive outside the three patterns: the rows have different
// lengths. One reduce_by_key over the nonzeros k, keyed by the row of k. The
// block lists only non-empty rows (EpsInvBlock::rows), so segment r is row r
// and the sums land in y directly.
void spmv_csr(const size_t* rowptr, const size_t* cols, const cplx* vals_in,
              const cplx* x_in, cplx* y, size_t nrow) noexcept {
  const tc *vals = dev(vals_in), *x = dev(x_in);
  const size_t nnz = bkt::get(rowptr + nrow);
  auto row  = counted<size_t>([=] __device__ (size_t k) { return row_of(rowptr, nrow, k); });
  auto term = counted<tc>([=] __device__ (size_t k) { return vals[k] * x[cols[k]]; });
  auto end = thrust::reduce_by_key(thrust::device, row, row + nnz, term, thrust::make_discard_iterator(), dev(y),
                                   thrust::equal_to<size_t>(), add{});
  assert(size_t(end.second - dev(y)) == nrow && "spmv_csr: a row of eps^-1 is empty");
  (void)end;
}

cplx cdotu(const cplx* a_in, const cplx* b_in, size_t n) noexcept {
  const tc *a = dev(a_in), *b = dev(b_in);
  return parallel_reduce(n, [=] __device__ (size_t j) { return a[j] * b[j]; });
}

cplx cdotu_gather(const cplx* a_in, const size_t* idx, const cplx* b_in, size_t nrow) noexcept {
  const tc *a = dev(a_in), *b = dev(b_in);
  return parallel_reduce(nrow, [=] __device__ (size_t r) { return a[idx[r]] * b[r]; });
}

void region_sums(const cplx* a_in, const size_t* idx, const cplx* t_in, const cplx* tch_in,
                 size_t nrow, size_t rh, cplx& wing, cplx& body) noexcept {
  const tc *a = dev(a_in), *t = dev(t_in), *tch = dev(tch_in);
  wing += parallel_reduce(nrow, [=] __device__ (size_t r) {
    return r == rh ? tc(0,0) : a[idx[r]] * tch[r];
  });
  body += parallel_reduce(nrow, [=] __device__ (size_t r) {
    return r == rh ? tc(0,0) : a[idx[r]] * (t[r] - tch[r]);
  });
}


// --- batched forms: one launch per call instead of one per (a, b) ----------

void cdotu_batch(const cplx* A_in, size_t lda, size_t na, const cplx* B_in, size_t ldb, size_t nb,
                 size_t n, cplx* out) noexcept {
  const tc *A = dev(A_in), *B = dev(B_in);
  parallel_reduce_ab(na, nb, n, out, [=] __device__ (size_t a, size_t b, size_t j) {
    return A[a*lda + j] * B[b*ldb + j];
  });
}

void cdotu_gather_batch(const cplx* A_in, size_t lda, size_t na, const size_t* idx,
                        const cplx* B_in, size_t ldb, size_t nb, size_t nrow, cplx* out) noexcept {
  const tc *A = dev(A_in), *B = dev(B_in);
  parallel_reduce_ab(na, nb, nrow, out, [=] __device__ (size_t a, size_t b, size_t r) {
    return A[a*lda + idx[r]] * B[b*ldb + r];
  });
}

void region_sums_batch(const cplx* A_in, size_t lda, size_t na, const size_t* idx,
                       const cplx* T_in, const cplx* T0_in, size_t ldt, size_t nb,
                       size_t nrow, size_t rh, cplx* wing, cplx* body) noexcept {
  const tc *A = dev(A_in), *T = dev(T_in), *T0 = dev(T0_in);
  parallel_reduce_ab(na, nb, nrow, wing, [=] __device__ (size_t a, size_t b, size_t r) {
    return r == rh ? tc(0,0) : A[a*lda + idx[r]] * T0[b*ldt + r];
  });
  parallel_reduce_ab(na, nb, nrow, body, [=] __device__ (size_t a, size_t b, size_t r) {
    return r == rh ? tc(0,0) : A[a*lda + idx[r]] * (T[b*ldt + r] - T0[b*ldt + r]);
  });
}

void contract_conjl_batch(const cplx* A_in, size_t lda, size_t na, const cplx* B_in, size_t ldb, size_t nb,
                          const double* v, double scale, size_t n, cplx* out) noexcept {
  const tc *A = dev(A_in), *B = dev(B_in);
  parallel_reduce_ab(na, nb, n, out, [=] __device__ (size_t a, size_t b, size_t j) {
    return (conj(A[a*lda + j]) * B[b*ldb + j]) * (scale * v[j]);
  });
}

} // namespace bkt
