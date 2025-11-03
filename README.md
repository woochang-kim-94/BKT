# BlochKernelTool (BKT)

**BlochKernelTool (BKT)** is a high-performance computing program for computing various interaction kernels in the Bloch basis.  
The current version supports the evaluation of **electron-repulsion integrals (ERI)** with the **bare Coulomb interaction**.  
Future versions will include ERIs with the **screened Coulomb interaction** and the **Bethe–Salpeter equation (BSE) kernel**.  
BKT currently supports direct interface with **Quantum ESPRESSO** and SIESTA (experimental) for wavefunction input.

---

## 🧰 Requirements

To build **BlochKernelTool (BKT)**, the following software and libraries are required:

### Core
- **C++20-compatible compiler**  
  (e.g., `nvc++`, `g++-13`)
- **CMake ≥ 3.25**
- **MPI library** (e.g., OpenMPI or MPICH)

### Libraries
- **FFTW3** (for CPU FFT backend)  
- **HDF5** 

### GPU Backend (under development)
- **CUDA Toolkit**
- **cuFFT**

### Note on `mdspan`

BKT relies on **`mdspan`**, a lightweight, non-owning, multi-dimensional array view that enables efficient tensor manipulation on both host and device memory.  
Although `mdspan` is officially included in the **C++23 standard**, most compilers have not yet fully implemented it.  
To ensure portability, BKT includes the **Kokkos reference implementation** of `mdspan`.  

- For **CPU builds**, compilation uses the Kokkos `mdspan` implementation.  
- For **GPU builds**, BKT utilizes the `mdspan` implementation included in the **CUDA Toolkit**.  

This design provides consistent performance and interface compatibility across different hardware backends.

---

## 📦 Build Instructions

```bash
git clone https://github.com/woochangkim/BlochKernelTool.git
cd BlochKernelTool
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DUSE_GPU=ON ..
make -j
