# BlochKernelTool (BKT)

**BlochKernelTool (BKT)** is a high-performance computing program for computing various interaction kernels in the Bloch basis.  
The current version supports the evaluation of **electron-repulsion integrals (ERI)** with the **bare Coulomb interaction**.  
Future versions will include ERIs with the **screened Coulomb interaction** and the **Bethe–Salpeter equation (BSE) kernel**.  
BKT currently supports direct interface with **Quantum ESPRESSO** and SIESTA (experimental) for wavefunction input.

---

## Requirements

To build **BlochKernelTool (BKT)**, the following software and libraries are required:

### Core
- **C++20-compatible compiler**  
  (For CUDA builds, nvc++ is required)
- **CMake ≥ 3.25**
- **MPI** 
- **HDF5** 

### Libraries
- **FFTW3** (for CPU FFT backend)  

### GPU Backend (under development)
- **CUDA Toolkit**
- **cuFFT** (for GPU FFT backend)

### Note on `mdspan`

BKT relies on **`mdspan`**, a lightweight, non-owning, multi-dimensional array view that enables efficient tensor manipulation on both host and device memory.  
Although `mdspan` is officially included in the **C++23 standard**, most compilers have not yet fully implemented it.  
To ensure portability, BKT includes the **Kokkos reference implementation** of `mdspan`.  

- For **CPU builds**, compilation uses the Kokkos `mdspan` implementation.  
- For **GPU builds**, BKT utilizes the `mdspan` implementation included in the **CUDA Toolkit**.  

---

## Build Instructions

```bash
git clone https://github.com/woochangkim/BlochKernelTool.git
cd BlochKernelTool
mkdir build && cd build
cmake ..
make -j
```
For CUDA build, add -DBKT_CUDA=ON.

--- 

## Validation of ERI Kernel

The figure below compares matrix elements of the ERIs (exchange part) computed by **BlochKernelTool (BKT)** with those obtained from **Quantum ESPRESSO (QE)**.  
The maximum error between matrix elements max is below 1e-6 a.u.

<p align="center">
  <img src="example/hbn/comparison_scatter.png" width="400" alt="Comparison of ERI matrix elements">
</p>


## Performance Benchmark

Results were obtained for hBN with a fixed FFT grid and k-point sampling with OMP_THREADS = 1.
All benchmarks were performed on the CPU node of Purmultter.

| # of MPI ranks | Wall time (s) | 
|----------------:|--------------:|
| 1               | 791           |
| 2               | 398           |
| 4               | 203           |
| 8               | 108           |
| 16              | 71            |
| 32              | 63            |
