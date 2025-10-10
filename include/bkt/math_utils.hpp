// include various linear alegbra and array operation 

#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"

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
 * @brief scale * sum_G ( l_tmp_raw(G) * vqg(G) * r_tmp_raw(G) )
 * @param ltmp pointer to the first (left) pair product array; fft(uaq(r).conj * (uik(r))).conj. Should be aligned.
 * @param rtmp pointer to the second (right) pair product array; fft(ubq(r).conj * (ujk(r))). Should be aligned.
 * @param vqg pointer to the real array of vqg. Should be aligned.
 * @param scale scaling factor (usually vol/(nfft*nfft))
 */
cplx kexx_elem(const cplx* RESTRICT ltmp,
               const cplx* RESTRICT rtmp,
               const double* RESTRICT vqg,
               double scale,
               size_t ng) noexcept;

} // namespace bkt
