#!/usr/bin/env python3
"""Compare a BSE spectrum assembled from BKT kernels against BerkeleyGW's absorption.x.

Usage:  python3 bse_spectrum_vs_bgw.py bkt.inp kx.bkt.h5 kd.bkt.h5 eigenvalues.dat

This closes the loop from wavefunctions to excitons. It reuses the assembly in
tools/bse_hamiltonian.py rather than reimplementing it, so what is checked here
is the same code a user runs.

The agreement is NOT at the level of the kernel comparison, and that is
BerkeleyGW's doing rather than BKT's. absorption.x rebuilds the q -> 0 head from
an interpolated table of eps^-1(0,0) against |q+G| (the "Epsdiag" step, which
runs even under skip_interpolation; the table is written to epsdiag.dat and its
q-values carry nine digits). Assembling H from BerkeleyGW's OWN bsemat.h5 --
with no BKT involvement at all -- reproduces the same 1.6e-6 eV difference
against absorption.x's printed eigenvalues, so it is not something BKT
introduces. BKT's K^d agrees with the same kernel reconstructed from bsemat.h5
to 1.5e-11 Hartree.

The lowest eigenvalue, which is the number anyone actually quotes, agrees to
3e-8 eV -- the resolution of the eight significant digits absorption.x prints.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import bse_hamiltonian as bh          # noqa: E402

TOL = 1e-5      # eV default; callers override. The recorded value in
                # tests/regression.py is the real check either way.


def main(inp="bkt.inp", kx_path="kx.bkt.h5", kd_path="kd.bkt.h5",
         ref_path="eigenvalues.dat", tol=TOL):
    tol = float(tol)
    cfg, kpts = bh.read_bkt_input(inp)
    Kx, mx = bh.read_kernel(kx_path, "Kx")
    Kd, _ = bh.read_kernel(kd_path, "Kd")
    nk, nv, nc = Kx.shape[0], Kx.shape[2], Kx.shape[3]
    n = nk * nv * nc

    vlo, vhi = bh.band_range(cfg, "val_bands")
    clo, chi = bh.band_range(cfg, "cond_bands")
    noncolin = str(cfg.get("noncolin", "false")).lower() in ("true", "t", "1", ".true.")
    fx = 1.0 if noncolin else 2.0

    el, order = bh.eigenvalues_from_qe(f"{cfg.get('prefix','pwscf')}.save", kpts)
    el = el[order]
    dE = (el[:, clo - 1:chi][:, None, :] - el[:, vlo - 1:vhi][:, :, None]).reshape(n)

    H = (fx * bh.to_matrix(Kx) - bh.to_matrix(Kd)) / nk
    H = 0.5 * (H + H.conj().T)
    H[np.diag_indices(n)] += dE
    w = np.sort(np.linalg.eigvalsh(H)) * bh.HARTREE

    ref = np.sort(np.loadtxt(ref_path)[:, 0])
    print(f"    nk = {nk}, nv = {nv}, nc = {nc} -> {n} transitions; "
          f"exchange multiplicity {fx:g}")
    if len(ref) != n:
        print(f"    FAIL  {ref_path} holds {len(ref)} eigenvalues, we assembled {n}")
        return 1

    scale = np.abs(ref).max()
    ok = True
    for name, d in (("spectrum", np.abs(w - ref).max()),
                    ("lowest", abs(w[0] - ref[0]))):
        rel = d / scale
        good = d <= tol
        ok &= good
        print(f"    {'PASS' if good else 'FAIL'}  {name:9s} max |diff| {d:.3e} eV"
              f"   rel {rel:.2e}")
    print(f"    lowest exciton  BKT {w[0]:.8f} eV   BerkeleyGW {ref[0]:.8f} eV")
    print("\n    " + ("SPECTRUM CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
