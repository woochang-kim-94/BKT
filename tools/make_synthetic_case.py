#!/usr/bin/env python3
"""Write a synthetic BKT case at a chosen scale: random u(G), random sparse eps^-1.

    python3 make_synthetic_case.py -o scratch/synth/moire30 --nsc 30 --kgrid 6 6 \\
        --nv 15 --nc 30 --jobs 32

Nothing here is physical. The point is the SCALE: the files have the shapes,
sizes and sparsity a real calculation of that size would have, so memory,
transform counts, I/O and device residency can be measured before the real
wavefunctions and screening exist. What is kept faithful:

  - the cell: an nsc x nsc x 1 supercell of monolayer WSe2 (the 32x32 test's
    unit cell), FFT grid (25 nsc, 25 nsc, 192);
  - u_nk(G): one file per k-point in the per-k layout BKT reads
    (<prefix>.save/wfc{ik}.hdf5, evc (nbnd, 2 npol ng) and MillerIndices
    (ng, 3)), on the sphere |k+G|^2 <= ecutwfc, each band normalised to 1;
  - eps^-1(q): the sparse format of tools/fold_epsmat.py, rows on the sphere
    |q+G|^2 <= ecuteps, block diagonal over the nsc^2 cosets of G modulo the
    unit-cell reciprocal lattice, every block dense -- the sparsity pattern of
    a folded unit-cell screening (formalism 7.2). Values are delta plus noise.

What is not: the numbers. Every k-point gets its own random bands, so there is
no band structure, no symmetry, and the kernel that comes out means nothing.
The checks that still apply are the ones that need no oracle: rank, thread,
tile and cache invariance, and CPU against device.

Only the band window is written: the files hold nv + nc bands, valence first,
so val_bands = 1..nv and cond_bands = nv+1..nv+nc.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py

BOHR = 1.8897261254578281          # Angstrom -> Bohr
A_UC_ANG = np.array([[3.28, 0.0, 0.0],                 # monolayer WSe2, as in
                     [1.64, 2.8405633244, 0.0],        # the 32x32 test case
                     [0.0, 0.0, 25.0]])
GRID_UC = np.array([25, 25, 192], dtype=np.int64)
ICUTV_SLAB = 6
GiB = float(2**30)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def fold(x):
    """Fold a crystal coordinate into [-1/2, 1/2)."""
    return x - np.floor(x + 0.5)


def kgrid_points(n1, n2):
    """Uniform n1 x n2 x 1 grid through Gamma, crystal coordinates; Gamma first."""
    return np.array([[fold(i / n1), fold(j / n2), 0.0]
                     for i in range(n1) for j in range(n2)])


def sphere(kcrys, bvec, grid, ecut):
    """Miller indices (n, 3) with |k + G|^2 <= ecut (Bohr^-2, i.e. Ry).

    Enumerated inside the bounding box of the sphere, one slab of the first
    index at a time, so the full FFT box is never materialised.
    """
    # |m_j + k_j| <= sqrt(ecut) |a_j| / (2 pi) bounds each Miller index
    avec = 2.0 * np.pi * np.linalg.inv(bvec).T
    mmax = np.ceil(np.sqrt(ecut) * np.linalg.norm(avec, axis=1) / (2.0*np.pi)).astype(int) + 1
    if (mmax >= grid // 2).any():
        raise SystemExit(f"the sphere of {ecut} Ry (|m| up to {mmax}) does not fit "
                         f"the FFT box {tuple(grid)}")
    m2 = np.arange(-mmax[1], mmax[1] + 1)
    m3 = np.arange(-mmax[2], mmax[2] + 1)
    M2, M3 = np.meshgrid(m2, m3, indexing="ij")
    out = []
    for m1 in range(-mmax[0], mmax[0] + 1):
        c = ((m1 + kcrys[0]) * bvec[0][None, None, :]
             + (M2 + kcrys[1])[..., None] * bvec[1][None, None, :]
             + (M3 + kcrys[2])[..., None] * bvec[2][None, None, :])
        keep = (c * c).sum(-1) <= ecut
        if keep.any():
            out.append(np.stack([np.full(keep.sum(), m1), M2[keep], M3[keep]], axis=1))
    return np.concatenate(out).astype(np.int32)


def box_offset(mill, grid):
    """Row-major FFT-box offset (r1, r2, r3), r3 fastest, as BKT addresses it."""
    w = np.mod(mill.astype(np.int64), grid[None, :])
    return (w[:, 0] * grid[1] + w[:, 1]) * grid[2] + w[:, 2]


# --------------------------------------------------------------------------
# wavefunctions
# --------------------------------------------------------------------------
def write_wfc(job):
    path, ik, kcrys, bvec, grid, ecut, nbnd, npol, seed = job
    mill = sphere(kcrys, bvec, grid, ecut)
    ng = len(mill)
    with h5py.File(path, "w") as f:
        f.attrs["gamma_only"] = np.bytes_(".FALSE.")
        f.attrs["igwx"] = np.int32(ng)
        f.attrs["ngw"] = np.int32(ng)
        f.attrs["ik"] = np.int32(ik + 1)
        f.attrs["ispin"] = np.int32(1)
        f.attrs["nbnd"] = np.int32(nbnd)
        f.attrs["npol"] = np.int32(npol)
        f.attrs["scale_factor"] = 1.0
        f.attrs["xk"] = kcrys @ bvec
        d = f.create_dataset("MillerIndices", data=mill)
        for j in range(3):
            d.attrs[f"bg{j+1}"] = bvec[j]
        evc = f.create_dataset("evc", shape=(nbnd, 2 * npol * ng), dtype="f8")
        for ib in range(nbnd):                      # one band in memory at a time
            rng = np.random.default_rng([seed, ik, ib])
            u = rng.standard_normal(2 * npol * ng)
            u /= np.sqrt((u * u).sum())             # sum_G |u(G)|^2 = 1 over both spinors
            evc[ib, :] = u
    return ik, ng


# --------------------------------------------------------------------------
# screening
# --------------------------------------------------------------------------
def eps_block(iq, qcrys, bvec, grid, nsc, ecut, noise, seed, is_q0):
    """One q: CSR over FFT-box offsets, dense within each coset of G."""
    mill = sphere(qcrys, bvec, grid, ecut)
    off = box_offset(mill, grid)
    order = np.argsort(off)
    off, mill = off[order], mill[order]
    coset = np.mod(mill[:, 0], nsc).astype(np.int64) * nsc + np.mod(mill[:, 1], nsc)

    nrow = len(off)
    by_coset = np.argsort(coset, kind="stable")     # rows of a coset, offsets ascending
    _, start, count = np.unique(coset[by_coset], return_index=True, return_counts=True)
    rowlen = np.empty(nrow, dtype=np.int64)
    for s, c in zip(start, count):
        rowlen[by_coset[s:s + c]] = c
    rowptr = np.zeros(nrow + 1, dtype=np.int64)
    np.cumsum(rowlen, out=rowptr[1:])
    nnz = int(rowptr[-1])

    rng = np.random.default_rng([seed, 1_000_000 + iq])
    cols = np.empty(nnz, dtype=np.int64)
    vals = noise * rng.standard_normal((nnz, 2))
    for s, c in zip(start, count):
        r = by_coset[s:s + c]                       # this coset's rows, ascending
        pos = rowptr[r][:, None] + np.arange(c)[None, :]
        cols[pos] = off[r][None, :]
        diag = rowptr[r] + np.arange(c)
        vals[diag, 0] += 0.8                        # eps^-1 = delta-like plus noise
        vals[diag, 1] = 0.0
    if is_q0:
        if off[0] != 0:
            raise SystemExit("q = 0 block without G = 0 among its rows")
        vals[rowptr[0], :] = (0.95, 0.0)            # eps^-1(q0; 0, 0), what the head model fits
    return off, rowptr, cols, vals


def write_w(path, qpts, bvec, avec, grid, nsc, ecut, noise, seed, link_q):
    nnzs, nrows = [], []
    with h5py.File(path, "w") as f:
        h = f.create_group("header")
        h["version"] = 1
        h["M"] = np.diag([nsc, nsc, 1]).astype(np.int64)
        h["detM"] = nsc * nsc
        h["avec_sc"] = avec                          # Bohr
        h["FFTgrid"] = grid
        h["nq"] = len(qpts)
        h["icutv"] = ICUTV_SLAB
        h["q0len"] = 1.0e-3                          # Bohr^-1
        h["source"] = np.bytes_("synthetic (tools/make_synthetic_case.py)")
        for iq, q in enumerate(qpts):
            is_q0 = iq == 0
            if link_q and iq >= 2:
                # one generic block shared by every q != 0: the rows are the
                # sphere around q1, a valid if off-centre row set for the rest
                f[f"mats/q{iq}"] = f["mats/q1"]
                nnzs.append(nnzs[1]); nrows.append(nrows[1])
                continue
            rows, rowptr, cols, vals = eps_block(iq, q, bvec, grid, nsc, ecut, noise, seed, is_q0)
            g = f.create_group(f"mats/q{iq}")
            g["rows"] = rows; g["rowptr"] = rowptr; g["cols"] = cols; g["vals"] = vals
            nnzs.append(len(cols)); nrows.append(len(rows))
            print(f"  q{iq:<3d} = ({q[0]:9.6f} {q[1]:9.6f} {q[2]:9.6f})  {len(rows)} rows  "
                  f"{len(cols)} nnz  fill {len(cols)/len(rows)**2:7.3%}", flush=True)
        p = f.create_group("qpoints")
        p["qpts"] = qpts
        p["is_q0"] = np.array([1] + [0] * (len(qpts) - 1), np.int64)
        p["nnz"] = np.array(nnzs, np.int64)
    return nrows, nnzs


# --------------------------------------------------------------------------
# input files
# --------------------------------------------------------------------------
def write_inp(path, calculation, a, args, kpts, grid):
    with open(path, "w") as f:
        f.write(f'prefix = "{args.prefix}"\n\nnoncolin = True\n\n')
        f.write(f"nr1 = {grid[0]}\nnr2 = {grid[1]}\nnr3 = {grid[2]}\n\n")
        f.write("CELL_PARAMETERS ang\n")
        for r in a:
            f.write(f"{r[0]:18.12f} {r[1]:18.12f} {r[2]:18.12f}\n")
        f.write(f'\ncalculation = "{calculation}"\n')
        f.write(f"val_bands  = 1 {args.nv}\n")
        f.write(f"cond_bands = {args.nv + 1} {args.nv + args.nc}\n")
        f.write(f"bare_coulomb_cutoff = {args.ecutbare}\n")
        f.write('truncation = "slab"\n')
        if calculation == "bse_direct":
            f.write(f"kgrid = {args.kgrid[0]} {args.kgrid[1]} 1\n")
            f.write('q0_head = "average"\nq0_wing = "zero"\n')
            f.write('w_file = "w_synth.h5"\n')
        f.write(f"\nK_POINTS crystal\n{len(kpts)}\n")
        for k in kpts:
            f.write(f"{k[0]:18.12f} {k[1]:18.12f} {k[2]:18.12f}\n")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True, help="case directory (created)")
    ap.add_argument("--nsc", type=int, required=True, help="supercell is nsc x nsc x 1")
    ap.add_argument("--kgrid", type=int, nargs=2, required=True, metavar=("N1", "N2"))
    ap.add_argument("--nv", type=int, required=True, help="valence bands in the window")
    ap.add_argument("--nc", type=int, required=True, help="conduction bands in the window")
    ap.add_argument("--ecutwfc", type=float, default=40.0, help="u(G) sphere, Ry")
    ap.add_argument("--ecutbare", type=float, default=40.0, help="bare_coulomb_cutoff, Ry")
    ap.add_argument("--ecuteps", type=float, default=4.4, help="screened sphere, Ry")
    ap.add_argument("--noise", type=float, default=1.0e-2, help="size of eps^-1 - delta")
    ap.add_argument("--prefix", default="synth")
    ap.add_argument("--seed", type=int, default=20260926)
    ap.add_argument("--jobs", type=int, default=1, help="processes writing wavefunction files")
    ap.add_argument("--link-k", action="store_true",
                    help="write wfc1 only and symlink the other k-points to it")
    ap.add_argument("--link-q", action="store_true",
                    help="write q0 and q1 only and hard-link the other q blocks to q1")
    ap.add_argument("--skip-wfc", action="store_true")
    ap.add_argument("--skip-w", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the sizes and write nothing")
    args = ap.parse_args()

    npol = 2
    nbnd = args.nv + args.nc
    a_ang = A_UC_ANG * np.array([args.nsc, args.nsc, 1])[:, None]
    avec = a_ang * BOHR
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T       # rows = b1, b2, b3, Bohr^-1
    grid = GRID_UC * np.array([args.nsc, args.nsc, 1])
    nfft = int(np.prod(grid))
    kpts = kgrid_points(*args.kgrid)
    nk = len(kpts)

    # --- the inventory, from the actual spheres at Gamma ---------------------
    ng = len(sphere(kpts[0], bvec, grid, args.ecutwfc))
    nsb = len(sphere(np.zeros(3), bvec, grid, args.ecutbare))
    nrow = len(sphere(np.zeros(3), bvec, grid, args.ecuteps))
    nnz = nrow * nrow // (args.nsc * args.nsc)        # dense cosets of equal size, roughly
    nvc2 = (args.nv * args.nc) ** 2
    print(f"cell {args.nsc} x {args.nsc} x 1 of WSe2, FFT box {tuple(int(g) for g in grid)} "
          f"({nfft:.3e} points)")
    print(f"k-grid {args.kgrid[0]} x {args.kgrid[1]}: {nk} k-points, {nk*nk} pairs; "
          f"nv = {args.nv}, nc = {args.nc}, npol = {npol}")
    print(f"  u(G) sphere            {ng:>12d} G   {npol*ng*16/2**20:9.1f} MiB per band")
    print(f"  u(G), all k and bands  {nk*nbnd*npol*ng*16/GiB:12.1f} GiB  (on disk too)")
    print(f"  u(r), one field        {npol*nfft*16/GiB:12.2f} GiB")
    print(f"  u(r), all k and bands  {nk*nbnd*npol*nfft*16/GiB:12.1f} GiB  (never materialised)")
    print(f"  bare sphere            {nsb:>12d} G   {nsb*16/2**20:9.1f} MiB per form factor")
    print(f"  x store, nv^2          {args.nv**2*nsb*16/GiB:12.2f} GiB")
    print(f"  M_cc, all nc^2         {args.nc**2*nsb*16/GiB:12.2f} GiB  (tiled)")
    print(f"  eps^-1 rows per q      {nrow:>12d}     ~{nnz:.3e} nnz, {nnz*24/GiB:.2f} GiB per q, "
          f"{nk*nnz*24/GiB:.1f} GiB on disk")
    print(f"  kernel, one array      {nk*nk*nvc2*16/GiB:12.2f} GiB  (N = {nk*args.nv*args.nc})")
    print(f"  product FFTs           {args.nv**2 + args.nc**2} per pair, "
          f"{nk*nk*(args.nv**2 + args.nc**2)} in all")
    if args.dry_run:
        return

    os.makedirs(os.path.join(args.out, args.prefix + ".save"), exist_ok=True)
    write_inp(os.path.join(args.out, "bkt.direct.inp"), "bse_direct", a_ang, args, kpts, grid)
    write_inp(os.path.join(args.out, "bkt.x.inp"), "bse_exchange", a_ang, args, kpts, grid)
    with open(os.path.join(args.out, "case.json"), "w") as f:
        json.dump({**vars(args), "nfft": nfft, "nk": nk, "ng_gamma": ng, "nsb": nsb,
                   "nrow_gamma": nrow, "FFTgrid": [int(g) for g in grid]}, f, indent=1)

    if not args.skip_wfc:
        t0 = time.time()
        save = os.path.join(args.out, args.prefix + ".save")
        jobs = [(os.path.join(save, f"wfc{ik+1}.hdf5"), ik, kpts[ik], bvec, grid,
                 args.ecutwfc, nbnd, npol, args.seed)
                for ik in range(1 if args.link_k else nk)]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for ik, n in ex.map(write_wfc, jobs):
                print(f"  wfc{ik+1}.hdf5  {n} G", flush=True)
        if args.link_k:
            for ik in range(1, nk):
                p = os.path.join(save, f"wfc{ik+1}.hdf5")
                if os.path.lexists(p):
                    os.remove(p)
                os.symlink("wfc1.hdf5", p)
            print(f"  wfc2..wfc{nk}: symlinks to wfc1.hdf5")
        print(f"wavefunctions written in {time.time()-t0:.0f} s")

    if not args.skip_w:
        t0 = time.time()
        write_w(os.path.join(args.out, "w_synth.h5"), kpts, bvec, avec, grid, args.nsc,
                args.ecuteps, args.noise, args.seed, args.link_q)
        print(f"screening written in {time.time()-t0:.0f} s")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
