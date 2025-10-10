#include "bkt/math_utils.hpp"
#include <omp.h>
#include <iomanip>
#include <algorithm>
#include <execution>



namespace bkt {
void conj_mul_to_tmp(const cplx* RESTRICT xi_q, 
                     const cplx* RESTRICT xi_k,
                     cplx* RESTRICT tmp, 
                     size_t ng) noexcept{
  // tmp is alinged
  auto* _tmp = std::assume_aligned<AVX_ALIGN>(tmp);
  // Note, xi_q is a slicing of a whole xi_q array, so may not be aligned
  
  #pragma omp simd aligned(_tmp:AVX_ALIGN)
  for (size_t i = 0; i < ng; ++i) {
    const double ar = xi_q[i].real(), ai = xi_q[i].imag();
    const double br = xi_k[i].real(), bi = xi_k[i].imag();
    _tmp[i] = cplx(ar*br + ai*bi, -ai*br + ar*bi); // conj(a)*b
    //_tmp[i] = std::conj(xi_q[i]) * xi_k[i];
  }
}

cplx kexx_elem(const cplx* RESTRICT ltmp,
                  const cplx* RESTRICT rtmp,
                  const double* RESTRICT vqg,
                  double scale,
                  size_t ng) noexcept {
  // all arrays are alinged            
  auto* _ltmp = std::assume_aligned<AVX_ALIGN>(ltmp);
  auto* _rtmp = std::assume_aligned<AVX_ALIGN>(rtmp);
  auto* _vqg  = std::assume_aligned<AVX_ALIGN>(vqg);
  cplx sum(0.0, 0.0);
  double sr = 0.0, si = 0.0;

  #pragma omp simd aligned(_ltmp,_rtmp,_vqg:AVX_ALIGN) reduction(+:sr,si)
  for (size_t i = 0; i < ng; ++i) {
    const double w  = scale * _vqg[i];
    const double ar = _ltmp[i].real();
    const double ai = _ltmp[i].imag();
    const double br = _rtmp[i].real();
    const double bi = _rtmp[i].imag();
    // (ar + i ai) * (br + i bi) = (ar*br - ai*bi) + i (ar*bi + ai*br)
    sr += w * (ar*br - ai*bi);
    si += w * (ar*bi + ai*br);
    //sum += scale * _ltmp[i] * _rtmp[i] * _vqg[i];
  }
  return sum;
}

} // namespace bkt