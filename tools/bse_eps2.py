#!/usr/bin/env python3
"""Absorption eps2(omega) from a BSE Hamiltonian and the optical matrix elements (formalism 12.3).

    python3 tools/bse_eps2.py bkt.inp --hbse hbse.h5 --vmtxel vmtxel [--eta 0.05] [-o absorption_eh.dat]

H is taken as bse_hamiltonian.py wrote it (hbse.h5, run without --no-save-h), so the assembly -- kernels, 1/N_k,
exchange multiplicity, eigenvalue source, scissor -- is that tool's and is not repeated here. The dipoles are
BerkeleyGW's vmtxel, from bse_dipole.py or from BerkeleyGW itself. Following absp.f90:

    c_S     = |sum_t A_t(S) conj(s1_t)|^2 / n_s
    eps2(w) = 16 pi^2 / (V n_spinor) sum_S c_S exp(-(w-E_S)^2 / 2 eta^2) / (sqrt(2 pi) eta) * Ry

with V = Omega N_k (Bohr^3, Omega from CELL_PARAMETERS), w, E_S and eta in eV. The vmtxel order
[ik][ic][iv] (iv = 1 the VBM) is mapped onto BKT's [ik][iv][ic] (bands ascending), formalism 12.2.

Writes absorption_eh.dat (omega, eps2) and eigenvalues_eh.dat (E_S, c_S), as BerkeleyGW names them.

--shift adds a constant to every E_S (eV), e.g. a constant GW correction of the gap. In the Tamm-Dancoff H a
constant on the diagonal moves every eigenvalue by that constant and leaves the eigenvectors alone, so this is
exactly bse_hamiltonian.py --scissor for the spectrum; the dipoles keep their mean-field transition energies.
The E_S written to eigenvalues_eh.dat include the shift.
--eig-in takes (E_S, c_S) from an earlier eigenvalues_eh.dat instead of diagonalising H, to re-broaden or shift
a spectrum without --hbse/--vmtxel (the shift is added to the stored E_S).

--backend cupy diagonalises on a GPU (cuSOLVER). The NERSC python cupy (14.2) is built for CUDA 12, so on
Perlmutter point it at a CUDA 12 stack first (as of 2026-10-26; the default toolkit is 13.2):
    S=/opt/nvidia/hpc_sdk/Linux_x86_64/2024
    export CUDA_PATH=$S/cuda/12.4 CUDA_HOME=$S/cuda/12.4
    export LD_LIBRARY_PATH=$S/math_libs/12.4/lib64:$S/cuda/12.4/lib64:$LD_LIBRARY_PATH
On the WSe2 32x32 case (4096 states) cupy and numpy agree to 8e-15 eV in E_S and 2e-13 in eps2.
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bse_hamiltonian as bh        # noqa: E402
from fold_epsmat import read_bkt_inp  # noqa: E402

RYDBERG = 13.605693122994


def read_vmtxel(path):
    """(nk, nc, nv) s1 and the header of a BerkeleyGW vmtxel file."""
    raw = np.fromfile(path, dtype=np.uint8)
    nk, nc, nv, ns, opr = np.frombuffer(raw[4:24], dtype=np.int32)
    if ns != 1:
        raise SystemExit(f"{path}: nspin = {ns}, only 1 is supported")
    n = int(nk) * int(nc) * int(nv)
    s1 = np.frombuffer(raw[32:32 + 16 * n], dtype=np.complex128).reshape(nk, nc, nv)
    return s1, int(opr)


def diagonalise(a, nk_input):
    """E_S (eV) and c_S from hbse.h5's H and the vmtxel."""
    with h5py.File(a.hbse) as f:
        if "H" not in f:
            raise SystemExit(f"{a.hbse} has no H; rerun bse_hamiltonian.py without --no-save-h")
        nk, nv, nc = (int(f["bse_header"][x][()]) for x in ("nk", "nv", "nc"))
        H = f["H"][...]
    if nk != nk_input:
        raise SystemExit(f"{a.hbse} has {nk} k-points, the input file {nk_input}")
    H = H[..., 0] + 1j * H[..., 1]                                       # Hartree, S = (k, v, c), c fastest
    s1, opr = read_vmtxel(a.vmtxel)
    if s1.shape != (nk, nc, nv):
        raise SystemExit(f"{a.vmtxel} is {s1.shape} (k, c, v); the Hamiltonian is {(nk, nc, nv)}")
    # BKT row t = (ik, iv, ic), iv ascending in band index; vmtxel iv = 0 is the VBM
    s1_t = s1[:, :, ::-1].transpose(0, 2, 1).reshape(-1)

    if a.backend == "cupy":
        import cupy as cp
        w, A = (cp.asnumpy(x) for x in cp.linalg.eigh(cp.asarray(H)))
    else:
        w, A = np.linalg.eigh(H)
    E = w * bh.HARTREE                                                   # eV
    cs = np.abs(A.T @ np.conj(s1_t)) ** 2                                # / n_s, n_s = 1
    return E, cs, opr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="the BKT input file of the kernel run")
    p.add_argument("--hbse", default="hbse.h5", help="bse_hamiltonian.py output, with H")
    p.add_argument("--vmtxel", default="vmtxel")
    p.add_argument("--eta", type=float, default=0.05, help="Gaussian broadening (energy_resolution), eV")
    p.add_argument("--wmax", type=float, default=4.0, help="omega grid 0..wmax, eV")
    p.add_argument("--dw", type=float, default=0.01, help="omega step, eV")
    p.add_argument("-o", "--output", default="absorption_eh.dat")
    p.add_argument("--eig-out", default="eigenvalues_eh.dat")
    p.add_argument("--backend", choices=["numpy", "cupy"], default="numpy",
                   help="eigh on the CPU (LAPACK) or a GPU (cuSOLVER); cupy needs a GPU node")
    p.add_argument("--shift", type=float, default=0.0, help="constant added to every E_S, eV (e.g. GW gap correction)")
    p.add_argument("--eig-in", help="(E_S, c_S) from an earlier eigenvalues_eh.dat: no diagonalisation")
    a = p.parse_args()

    cfg, kpts = bh.read_bkt_input(a.input)
    avec, _ = read_bkt_inp(a.input)
    celvol = abs(np.linalg.det(avec))
    noncolin = str(cfg.get("noncolin", "false")).lower() in ("true", "t", "1", ".true.")
    nspinor = 2 if noncolin else 1

    nk = len(kpts)
    if a.eig_in:
        E, cs = np.loadtxt(a.eig_in, ndmin=2)[:, :2].T
        src, opr = a.eig_in, None
    else:
        E, cs, opr = diagonalise(a, nk)
        src = f"eigh {a.backend}"
    E = E + a.shift
    vol = celvol * nk
    pref = 16.0 * np.pi ** 2 / (vol * nspinor)
    omega = np.arange(0.0, a.wmax + 0.5 * a.dw, a.dw)
    eps2 = np.zeros_like(omega)
    for i0 in range(0, len(E), 4096):                                    # (omega x S) in blocks
        d = omega[:, None] - E[None, i0:i0 + 4096]
        eps2 += (np.exp(-d ** 2 / (2 * a.eta ** 2)) * cs[None, i0:i0 + 4096]).sum(1)
    eps2 *= pref * RYDBERG / (np.sqrt(2 * np.pi) * a.eta)

    np.savetxt(a.output, np.c_[omega, eps2], header=f"Column 1: omega (eV)\nColumn 2: eps2(omega)  [BKT, eta "
               f"{a.eta} eV, shift {a.shift:+.4f} eV]")
    np.savetxt(a.eig_out, np.c_[E, cs], header=f"E_S (eV, shift {a.shift:+.4f} included), "
               "c_S = |<0|e.v|S>|^2 (vmtxel units)")
    print(f"  {len(E)} states ({src}), V = {vol:.6e} Bohr^3 ({nk} k), n_spinor {nspinor}, eta {a.eta} eV, "
          f"shift {a.shift:+.4f} eV" + (f", vmtxel opr {opr}" if opr is not None else ""))
    print(f"  lowest      {'  '.join(f'{x:.6f}' for x in E[:6])} eV")
    print(f"  brightest   {'  '.join(f'{E[i]:.4f}({cs[i]:.3e})' for i in np.argsort(cs)[::-1][:4])}")
    print(f"  sum(c_S) = {cs.sum():.6e};  eps2 peak {eps2.max():.4f} at {omega[eps2.argmax()]:.2f} eV")
    print(f"  wrote {a.output}, {a.eig_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
