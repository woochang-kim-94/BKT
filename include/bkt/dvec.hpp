#pragma once
#include <algorithm>
#include <cstring>
#include <vector>

/**
 * @brief The device-residency seam (STYLE.md C.5, gpu_backend_notes 4.1).
 *
 * bkt::dvec<T> is where a buffer that kernels touch lives: a plain
 * zero-initialised host vector in the CPU build, a thrust::device_vector in
 * the CUDA build. bkt::raw(v) is the pointer the primitives take, bkt::copy
 * is the only bus crossing, bkt::get / bkt::set read or write ONE element
 * from the host (a one-element copy on the device; use only outside hot
 * loops), bkt::zero clears a range, bkt::sync waits for the device queue
 * (nothing to wait for on the host; timers call it before reading the clock). A driver written with these compiles
 * unchanged on either backend; which container a buffer uses is its
 * residency declaration.
 */
#if defined(BKT_CUDA)
  #include <thrust/device_vector.h>
  #include <thrust/device_ptr.h>
  #include <thrust/copy.h>
  #include <cuda_runtime.h>
  namespace bkt {
    template<class T> using dvec = thrust::device_vector<T>;
    template<class T> T* raw(dvec<T>& v) { return thrust::raw_pointer_cast(v.data()); }
    template<class T> const T* raw(const dvec<T>& v) { return thrust::raw_pointer_cast(v.data()); }
    template<class In, class Out> void copy(In first, In last, Out dest) { thrust::copy(first, last, dest); }
    template<class T> T get(const T* p) { thrust::device_ptr<const T> d(p); return d[0]; }
    template<class T> void set(T* p, const T& v) { thrust::device_ptr<T> d(p); d[0] = v; }
    template<class T> void zero(T* p, size_t n) { cudaMemset(p, 0, n * sizeof(T)); }
    inline void sync() { cudaDeviceSynchronize(); }
  }
#else
  namespace bkt {
    template<class T> using dvec = std::vector<T>;
    template<class T> T* raw(dvec<T>& v) { return v.data(); }
    template<class T> const T* raw(const dvec<T>& v) { return v.data(); }
    template<class In, class Out> void copy(In first, In last, Out dest) { std::copy(first, last, dest); }
    template<class T> T get(const T* p) { return *p; }
    template<class T> void set(T* p, const T& v) { *p = v; }
    template<class T> void zero(T* p, size_t n) { std::memset(p, 0, n * sizeof(T)); }
    inline void sync() {}
  }
#endif
