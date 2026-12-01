# Bloch Kernel Tool (BKT)

**Bloch Kernel Tool (BKT)** computes interaction kernels in the Bloch basis. It runs on both CPUs and GPUs, while maintaining a close resemblance between the two backends for readability.

It computes:

- the **Bethe–Salpeter equation (BSE) kernel**: the exchange term with the bare Coulomb interaction and the direct term with the screened interaction, at zero or finite exciton momentum;
- **electron-repulsion integrals (ERI)** with the bare Coulomb interaction.

Wavefunctions are read from **Quantum ESPRESSO**; SIESTA is supported through a converter (experimental). The screening is read from **BerkeleyGW**.

<p align="center">
  <img src="docs/eps2_moire_wse2.png" width="480" alt="Imaginary part of the dielectric function of a WSe2/WS2 moiré superlattice">
</p>

Imaginary part of the dielectric function of the WSe<sub>2</sub>/WS<sub>2</sub> moiré superlattice including 3,903 atoms, from the BSE on a 6×6 k-grid with 20 valence and 20 conduction bands, including spin-orbit coupling. Computing the two BSE kernels took 56 GPU-hours on 16 NVIDIA A100 GPUs, about 3.5 hours of wall time.

## Requirements

- GCC 13 or newer, CMake, MPI, HDF5
- FFTW3 (CPU build)
- CUDA Toolkit with cuFFT (GPU build; compiled with `nvcc`, using GCC as the host compiler)

Tested with GCC 14 and CUDA 13.2.

### Note on `mdspan`

BKT relies on **`mdspan`**, a lightweight, non-owning, multi-dimensional array view that enables efficient tensor manipulation on both host and device memory.
Although `mdspan` is part of the **C++23 standard**, most compilers have not yet fully implemented it, so BKT includes the **Kokkos reference implementation** as a git submodule (`external/mdspan`).

- **CPU builds** use the Kokkos `mdspan` implementation.
- **GPU builds** use the `mdspan` implementation included in the **CUDA Toolkit**.

## Build

```bash
git submodule update --init
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFFTW_DIR=<fftw>/lib -DFFTW_INC=<fftw>/include -DHDF5_DIR=<hdf5>
cmake --build build -j
```

Add `-DBKT_CUDA=ON -DCMAKE_CUDA_COMPILER=nvcc -DCMAKE_CUDA_HOST_COMPILER=g++` for the GPU build.

## Documentation

- [`docs/INPUT.md`](docs/INPUT.md): how to run `bkt.x` and every input key.
- [`docs/conventions.pdf`](docs/conventions.pdf): the physics and conventions, file formats, and the correspondence with BerkeleyGW (source: `docs/conventions.tex`).

## Tests

The regression suite runs on monolayer WSe2; the reference data (about 170 MB) are attached to the GitHub release.

```bash
tests/fetch_refdata.sh <dir> && export BKT_REFDATA=<dir>/bkt-refdata
python3 tests/regression.py --run --golden --srun "srun -n 9 -c 2"
```

See [`tests/README.md`](tests/README.md).

## License

MIT, see [`LICENSE`](LICENSE). Copyright (c) 2025-2026 Woochang Kim.
