# Tests

## Reference data

The regression suite runs BKT on a small physical case, monolayer WSe2 with
spin-orbit on a 3x3x1 k-grid (2 valence x 2 conduction bands), and compares
with a BerkeleyGW calculation that read the same wavefunction file. The data
are about 170 MB and are attached to the GitHub release, not stored in git:

    tests/fetch_refdata.sh <dir>
    export BKT_REFDATA=<dir>/bkt-refdata

## Running

    python3 tests/regression.py --run --golden --srun "srun -n 9 -c 2"
    python3 tests/regression.py --invariants --ranks 4,9 --srun "srun -n 9 -c 2"

`--srun` is the MPI launcher (`"mpirun -n 9"` works as well); `--bkt` names
the binary, default `build/bkt.x`. Without `--run` the existing outputs are
checked and BKT is not rerun.

## What is checked

| case | what it pins down | recorded agreement |
|------|-------------------|--------------------|
| `wse2.kx` | exchange kernel against BerkeleyGW `bsemat.h5` | 1e-15 |
| `wse2.kd` | direct kernel, head / wing / body, against `bsemat.h5` | 5e-15 / 9e-10 / 2e-9 |
| `wse2.total` | `Kd - Kx` against the assembled `kernel.h5` | 1e-9 |
| `wse2.spectrum` | exciton energies from `tools/bse_hamiltonian.py` against `absorption.x` | 1e-6 eV |
| `wse2.kexx` | the bare exchange kernel's own symmetries (no BerkeleyGW counterpart) | 5e-15 |

The numbers in `regression.py` are not tolerances anyone chose: they are what
the code produced when each feature was validated. A value that moves by more
than a factor of 10 is reported in either direction, because an unexplained
improvement usually means the comparison stopped testing what it used to.

The 1e-9 of the wing and body and the 1e-6 eV of the spectrum are ceilings of
the comparison, not of BKT: the stored q-points carry nine digits, and
`absorption.x` rebuilds the q -> 0 head from an interpolated table.

`--golden` compares each output with a stored copy of itself, by
`max|diff| / max|value|`, limit 1e-13. This is the check for a change that is
meant to leave the results alone; agreement with BerkeleyGW at 1e-9 would not
notice a change of 1e-12. `--bless` re-records the golden copies and is for a
deliberate change of the physics only.

`--invariants` runs checks that need no reference: the same result for two
rank counts, for different tile and cache sizes, with form factors tiled or
resident, and after a stopped run is continued from its part files. The gate
is 1e-12 (`--bitwise-tol`). A strict-IEEE CPU build (`-DBKT_FAST_MATH=OFF`)
gives exactly 0 and `--bitwise-tol 0` demands it; the default `-Ofast` build
and a CUDA binary reorder sums at the 1e-16 level.

The other cases listed in `regression.py` (supercell folding, a 32x32 k-grid)
need larger data sets that are not distributed; they are skipped when their
directory is absent.

`tests/strict_compare.py --a A/bkt.x --b B/bkt.x` runs two binaries on every
case and reports the largest difference. Between two strict-IEEE CPU builds
(`-DBKT_FAST_MATH=OFF`) of code that should compute the same thing it is 0.0;
a CUDA build against a strict CPU build is gated at 1e-12.

## Without reference data

`tools/make_synthetic_case.py` writes a complete case of any size with random
wavefunctions and screening. It tests consistency (ranks, tiles, caches,
restart, CPU against GPU) and memory and time at scale. It says nothing about
the physics.
