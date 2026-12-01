# BKT input

`bkt.x <input file>` (default `bkt.inp`). The input is `key = value` lines, `#`
starts a comment, plus two blocks in Quantum ESPRESSO's form,
`CELL_PARAMETERS {ang|bohr|alat}` and `K_POINTS crystal`. Wavefunctions are
read from `<prefix>.save/wfc<ik>.hdf5`, in the order of `K_POINTS`.

| Key | Meaning | Default |
|---|---|---|
| `calculation` | `bse_exchange`, `bse_direct`, `exchange_kernel` (ERI), `eps_check` | required |
| `prefix` | prefix of the `.save` directory | required |
| `noncolin` | spinor wavefunctions | `False` |
| `nr1`, `nr2`, `nr3` | FFT grid, as printed by the DFT code | required |
| `val_bands`, `cond_bands` | inclusive 1-based band ranges, e.g. `val_bands = 45 46` | required for BSE |
| `bare_coulomb_cutoff` | cutoff of the bare Coulomb G-sum, Ry; `0` = whole FFT box | `0` |
| `truncation` | Coulomb truncation, `none` or `slab`; must match the screening | `none` |
| `exciton_Q` | exciton momentum, crystal coordinates, a vector of the k-grid | `0 0 0` |
| `w_file` | sparse inverse dielectric matrix from `tools/fold_epsmat.py` (direct term) | `w.bkt.h5` |
| `q0_head` | q = 0 head of the direct term: `zero` or `average` (mini-Brillouin-zone average; needs `kgrid` and slab truncation) | `zero` |
| `q0_wing` | q = 0 wing of the direct term: `zero` or `keep` | `zero` |
| `kgrid` | k-grid divisions, for `q0_head = average` | — |
| `fft_plan` | FFTW planning effort: `estimate`, `measure`, `patient` | `estimate` |
| `epsmat_file`, `eps0mat_file` | BerkeleyGW dielectric matrices, read by `eps_check` only | `epsmat.h5`, `eps0mat.h5` |

Capacity keys. They decide how much memory is used and never a value of the result; left unset, they are chosen at startup from the memory the job was given, and the choice is printed.

| Key | Meaning |
|---|---|
| `u_cache` | real-space wavefunctions held at once (`0` = all) |
| `k_cache` | k-points of plane-wave coefficients held in host memory, the rest read from file when needed (`0` = all) |
| `cc_tile` | direct term: conduction form factors held at once (`0` = all) |
| `vc_tile`, `vc_store` | exchange term: form factors of the second and of the first k-point held at once (`vc_tile = 0` = every k-point resident) |

**Restart.** The BSE drivers save finished k-point pairs to `kd.parts/` and `kx.parts/` while they run. Running the same input again continues from them; the directory is removed once the kernel is written. Delete it to start afresh.
