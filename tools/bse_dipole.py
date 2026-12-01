#!/usr/bin/env python3
"""Optical matrix elements for the BSE, in BerkeleyGW's vmtxel format (formalism 12.1-12.3).

    python3 tools/bse_dipole.py bkt.inp --eqp eqp.dat [--pol 1 0 0 | --pol-crystal 1 0 0] [-o vmtxel]

The momentum matrix element of each transition in the BSE window,

    p_cv(k) . e = sum_G sum_sigma conj(c_ck,sigma(G)) (k+G).e c_vk,sigma(G)        [Bohr^-1]

read straight from <prefix>.save/wfc{ik}.hdf5, and stored as BerkeleyGW does, as the velocity over the
transition energy:

    s1 = 2 (p_cv . e) / (E_c - E_v)[Ry]        (v = 2p in Rydberg units)

k + G is taken in Cartesian Bohr^-1 from the input's CELL_PARAMETERS, the K_POINTS crystal coordinates and the
files' MillerIndices, never from the files' xk/bg: QE writes those in Bohr^-1, but a converter need not (the first
SIESTA2BGW npy2qe wrote 2 pi / alat), so the result does not depend on them. Only the band rows of the window are read.

Polarisation: --pol is a Cartesian direction; --pol-crystal is BerkeleyGW's `polarization`, which is a direction
in the reciprocal crystal basis (1 0 0 = b1; pinned against BerkeleyGW's own vmtxel, formalism 12.2). Either is
normalised.

The transition energies come from the same sources as bse_hamiltonian.py (--eqp, --el-from, or the QE XML) and
are the mean-field ones: no scissor. Under mpi4py the k-points are spread over the ranks.

Output layout (absp_io.f90 write_vmtxel), Fortran unformatted sequential: record 1 nkpt, ncb, nvb, nspin, opr
(int32); record 2 s1 (complex128), index iv fastest, then ic, then ik, with iv = 1 the VBM and ic = 1 the CBM.
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bse_hamiltonian as bh        # noqa: E402  (input grammar, band windows, eigenvalue sources)
from fold_epsmat import read_bkt_inp  # noqa: E402  (CELL_PARAMETERS in Bohr)


def momentum(wfc, kcrys, bvec, e, bands):
    """p . e (Bohr^-1) between all rows of `bands` (0-based, ascending) at one k: (nb, nb), [row, col] = <row|p.e|col>."""
    with h5py.File(wfc) as f:
        npol = int(f.attrs["npol"])
        mil = f["MillerIndices"][...]
        lo, hi = bands[0], bands[-1] + 1
        ev = f["evc"][lo:hi, :]
    ng = mil.shape[0]
    c = ev.view(np.complex128).reshape(hi - lo, npol, ng)[np.asarray(bands) - lo]
    kGe = ((kcrys[None, :] + mil) @ bvec) @ e                            # (ng,)
    cr = c.reshape(len(bands), npol * ng)
    return np.conj(cr) @ (np.tile(kGe, npol)[:, None] * cr.T)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="the BKT input file of the kernel run (prefix, cell, bands, K_POINTS)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--pol", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Cartesian polarisation (default x)")
    g.add_argument("--pol-crystal", type=float, nargs=3, metavar=("B1", "B2", "B3"),
                   help="BerkeleyGW `polarization`: reciprocal crystal direction")
    p.add_argument("--eqp", help="BerkeleyGW eqp.dat, read as bse_hamiltonian.py does")
    p.add_argument("--el-from", help="eigenvalues from a BerkeleyGW mf_header (bsemat.h5, WFN.h5)")
    p.add_argument("-o", "--output", default="vmtxel")
    a = p.parse_args()

    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    except ImportError:
        comm = None
    rank, size = (comm.Get_rank(), comm.Get_size()) if comm else (0, 1)

    cfg, kpts = bh.read_bkt_input(a.input)
    avec, _ = read_bkt_inp(a.input)                                      # Bohr, rows a_i
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T                           # Bohr^-1, rows b_i
    vlo, vhi = bh.band_range(cfg, "val_bands")
    clo, chi = bh.band_range(cfg, "cond_bands")
    nv, nc, nk = vhi - vlo + 1, chi - clo + 1, len(kpts)
    prefix = cfg.get("prefix", "pwscf")
    if a.pol_crystal is not None:
        e = np.asarray(a.pol_crystal) @ bvec
    else:
        e = np.asarray(a.pol if a.pol is not None else (1.0, 0.0, 0.0))
    e = e / np.linalg.norm(e)

    if a.eqp:
        el, order = bh.eigenvalues_from_eqp(a.eqp, kpts, chi)
    elif a.el_from:
        el, order = bh.eigenvalues_from_h5(a.el_from, kpts)
    else:
        el, order = bh.eigenvalues_from_qe(f"{prefix}.save", kpts)
    el = el[order]                                                       # (nk, nb) Hartree, input k order

    bands = list(range(vlo - 1, vhi)) + list(range(clo - 1, chi))        # 0-based
    s1 = np.zeros((nk, nc, nv), dtype=np.complex128)                     # [ik][ic][iv], iv = 0 the VBM
    for ik in range(rank, nk, size):
        P = momentum(f"{prefix}.save/wfc{ik + 1}.hdf5", kpts[ik], bvec, e, bands)
        for ic in range(nc):
            for iv in range(nv):
                bv, bc = vhi - 1 - iv, clo - 1 + ic                      # VBM first, CBM first
                dE_ry = 2.0 * (el[ik, bc] - el[ik, bv])
                s1[ik, ic, iv] = 2.0 * P[nv + ic, nv - 1 - iv] / dE_ry
        print(f"  rank {rank}: k {ik + 1}/{nk}", flush=True)
    if comm:
        s1 = comm.reduce(s1, op=MPI.SUM, root=0)
    if rank:
        return 0

    with open(a.output, "wb") as fh:
        hdr = np.array([nk, nc, nv, 1, 1], np.int32)                     # nspin 1, opr 1 (momentum)
        np.array([hdr.nbytes], np.int32).tofile(fh); hdr.tofile(fh); np.array([hdr.nbytes], np.int32).tofile(fh)
        np.array([s1.nbytes], np.int32).tofile(fh); s1.tofile(fh); np.array([s1.nbytes], np.int32).tofile(fh)
    print(f"  polarisation (Cartesian) {np.array2string(e, precision=6)}")
    print(f"  wrote {a.output}: {nk} k x {nc} c x {nv} v, |s1| max {np.abs(s1).max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
