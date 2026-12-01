// include various linear alegbra and array operation 

#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/vcoul_generator.hpp"

namespace bkt {
/**
 * @brief conj(xi_q) * xi_k  ->  tmp
 * @param xi_q pointer to the first complex array, which will be conjugated
 * @param xi_k pointer to the second complex array
 * @param tmp pointer to the output complex array, which will be later fft'ed
 */
void conj_mul_to_tmp(const cplx* RESTRICT xi_q,
                     const cplx* RESTRICT xi_k,
                     cplx*       RESTRICT tmp,
                     size_t ng) noexcept;


/**
 * @brief tmp += conj(xi_q) * xi_k   (accumulating form of conj_mul_to_tmp)
 *
 * Used to build a spinor form factor, which is the sum over spinor components
 *   sum_pol conj(u^pol_q(r)) u^pol_k(r)
 * accumulated in real space before the single FFT. The Coulomb interaction is
 * spin diagonal, so the components add here and nowhere else.
 */
void conj_mul_acc_to_tmp(const cplx* RESTRICT xi_q,
                         const cplx* RESTRICT xi_k,
                         cplx*       RESTRICT tmp,
                         size_t ng) noexcept;


/**
 * @brief scale * sum_G ( l_tmp_raw(G) * vqg(G) * r_tmp_raw(G) )
 * @param ltmp pointer to the first (left) pair product array; fft(uaq(r).conj * (uik(r))).conj.
 * @param rtmp pointer to the second (right) pair product array; fft(ubq(r).conj * (ujk(r))).
 * @param vqg pointer to the real array of vqg.
 * @param scale scaling factor (usually vol/(nfft*nfft))
 */
cplx kexx_elem(const cplx* RESTRICT ltmp,
               const cplx* RESTRICT rtmp,
               const double* RESTRICT vqg,
               double scale,
               size_t ng) noexcept;


/**
 * @brief scale * sum_G ( conj(m1(G)) * vg(G) * m2(G) )
 *
 * The BSE exchange contraction. Unlike kexx_elem, the conjugate on the left
 * factor is explicit rather than hidden in the FFT sign convention: with the
 * form factors precomputed once and reused across k-pairs, there is no sign
 * choice left to hide it in, and a wrong conjugation here is invisible.
 *
 * @param m1 left form factor  M_vc(k1, G).
 * @param m2 right form factor M_v'c'(k2, G).
 * @param vg real interaction on the same G-grid.
 * @param scale scaling factor
 */
cplx contract_conjl(const cplx* RESTRICT m1,
                    const cplx* RESTRICT m2,
                    const double* RESTRICT vg,
                    double scale,
                    size_t ng) noexcept;

// ---------------------------------------------------------------------------
// Primitives of the BSE drivers: the arithmetic of the hot loops, on 1-D
// contiguous ranges (pointer + length). The drivers orchestrate, these
// compute. Each is deterministic and bitwise-stable within one binary, and
// is the reference every alternative implementation (library or device) is
// compared against.
// ---------------------------------------------------------------------------

/** out[j] = box[idx[j]] -- compress an FFT-box field onto a keep-list. */
void gather_idx(const cplx* RESTRICT box, const size_t* RESTRICT idx,
                size_t n, cplx* RESTRICT out) noexcept;
void gather_idx(const double* RESTRICT box, const size_t* RESTRICT idx,
                size_t n, double* RESTRICT out) noexcept;

/** box[idx[j]] = in[j] -- scatter a compacted field back onto the box. */
void scatter_idx(const cplx* RESTRICT in, const size_t* RESTRICT idx,
                 size_t n, cplx* RESTRICT box) noexcept;

/** out[j] = conj(a[j]) * w[j] with real w -- the x = conj(M) v build. */
void conj_mul_real(const cplx* RESTRICT a, const double* RESTRICT w,
                   cplx* RESTRICT out, size_t n) noexcept;

/** p[i] = exp(-2 pi i g i / n): one axis of the separable umklapp phase. */
/** vqg[ig] = v(q + G_ig) over a (ng, 3) list of G in Bohr^-1 (VcoulAt per element). */
void vcoul_box(const double* RESTRICT gvecs_bohr, size_t ng, const VcoulAt& v_at,
               double* RESTRICT vqg) noexcept;

/** out[j] = a[j] * s -- e.g. t0(r) = eps^-1(r, G_h) x(G_h). */
void scale_vec(const cplx* RESTRICT a, cplx s, cplx* RESTRICT out, size_t n) noexcept;

/** a[j] *= s -- the 1/sqrt(vol) normalisation after a transform. */
void scale_inplace(cplx* RESTRICT a, double s, size_t n) noexcept;

void phase_table(int g, size_t n, cplx* RESTRICT p) noexcept;

/** m(i,j,k) *= p1(i) p2(j) p3(k) over an (nr1, nr2, nr3) box. */
void phase_apply(cplx* RESTRICT m, const cplx* RESTRICT p1,
                 const cplx* RESTRICT p2, const cplx* RESTRICT p3,
                 size_t nr1, size_t nr2, size_t nr3) noexcept;

/** y[r] = sum_k vals[k] x[cols[k]] over CSR rows -- the W(q) apply. */
void spmv_csr(const size_t* RESTRICT rowptr, const size_t* RESTRICT cols,
              const cplx* RESTRICT vals, const cplx* RESTRICT x,
              cplx* RESTRICT y, size_t nrow) noexcept;

/** sum_j a[j] b[j], unconjugated -- the bare contraction over the sphere. */
cplx cdotu(const cplx* RESTRICT a, const cplx* RESTRICT b, size_t n) noexcept;

/** sum_r a[idx[r]] b[r], unconjugated -- the bare contraction over W rows. */
cplx cdotu_gather(const cplx* RESTRICT a, const size_t* RESTRICT idx,
                  const cplx* RESTRICT b, size_t nrow) noexcept;

/**
 * @brief The direct-term region accumulation over the stored W rows:
 *          wing += sum_{r != rh} a[idx[r]] * tch[r]
 *          body += sum_{r != rh} a[idx[r]] * (t[r] - tch[r])
 * with the head row rh handled separately by the caller.
 */
void region_sums(const cplx* RESTRICT a, const size_t* RESTRICT idx,
                 const cplx* RESTRICT t, const cplx* RESTRICT tch,
                 size_t nrow, size_t rh,
                 cplx& wing, cplx& body) noexcept;

// ---------------------------------------------------------------------------
// Batched contractions: every (row of A) x (row of B) dot in one call, one
// launch on the device (gpu_backend_notes 5.4). A has na rows of stride lda,
// B has nb rows of stride ldb; out is (na, nb) row-major. On the CPU each is
// the loop of the per-element primitive above, in the same order.
// ---------------------------------------------------------------------------

/** out[a][b] = sum_j A[a][j] * B[b][j], j < n. */
void cdotu_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                 const cplx* RESTRICT B, size_t ldb, size_t nb,
                 size_t n, cplx* RESTRICT out) noexcept;

/** out[a][b] = sum_r A[a][idx[r]] * B[b][r], r < nrow. */
void cdotu_gather_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                        const size_t* RESTRICT idx,
                        const cplx* RESTRICT B, size_t ldb, size_t nb,
                        size_t nrow, cplx* RESTRICT out) noexcept;

/** wing[a][b] = sum_{r != rh} A[a][idx[r]] * T0[b][r];  body[a][b] = sum_{r != rh} A[a][idx[r]] * (T[b][r] - T0[b][r]). */
void region_sums_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                       const size_t* RESTRICT idx,
                       const cplx* RESTRICT T, const cplx* RESTRICT T0, size_t ldt, size_t nb,
                       size_t nrow, size_t rh,
                       cplx* RESTRICT wing, cplx* RESTRICT body) noexcept;

/** out[a][b] = scale * sum_j conj(A[a][j]) * v[j] * B[b][j], j < n. */
void contract_conjl_batch(const cplx* RESTRICT A, size_t lda, size_t na,
                          const cplx* RESTRICT B, size_t ldb, size_t nb,
                          const double* RESTRICT v, double scale,
                          size_t n, cplx* RESTRICT out) noexcept;

} // namespace bkt
