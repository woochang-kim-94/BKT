#!/usr/bin/env python3
"""Compare BKT's assembled BSE kernel against a kernel.h5 from build_kernel.py.

Usage:  python3 kd_kx_vs_kernelh5.py kd.bkt.h5 kx.bkt.h5 kernel.h5

kernel.py assembles, for the spinor branch,

    w = (8 pi / (N_k Omega)) [ (head + wing + body) - exchange ]

carrying two conventions that BKT does not: the 1/N_k Brillouin-zone
normalisation, which belongs to the BSE Hamiltonian rather than the kernel, and
an overall sign relative to bsemat.h5.spec. Both are deliberate
pre-conditioning for a Hamiltonian builder. In BKT's Hartree units that gives

    Kd - Kx = (N_k / 2) * kernel

which is what this checks. The exchange multiplicity is 1, not 2: with spinors
the spin sum is already inside the band index, and BerkeleyGW skips its own x2
for exactly this reason (intkernel.f90:1133).

q = 0 is reported, not asserted. kernel.py zeroes the head there (miniq2 = 0)
and BerkeleyGW's stored q=0 wing is already zero, while BKT computing uniformly
retains a nonzero left wing.
"""
import sys
import numpy as np
import h5py

TOL = 1e-7


def _attr(dset, name):
    v = dset.attrs.get(name, b"?")
    return v.decode() if isinstance(v, bytes) else str(v)


def main(kd_path="kd.bkt.h5", kx_path="kx.bkt.h5", w_path="kernel.h5"):
    with h5py.File(kd_path) as f:
        Kd = f["Kd"][..., 0] + 1j * f["Kd"][..., 1]
        q0w = _attr(f["Kd"], "q0_wing")
    with h5py.File(kx_path) as f: Kx = f["Kx"][..., 0] + 1j * f["Kx"][..., 1]
    with h5py.File(w_path)  as f: W  = f["kernel"][..., 0] + 1j * f["kernel"][..., 1]
    nk = Kd.shape[0]

    # /kernel axes (k',k,c,v,c',v') -> BKT (k1,k2,v,c,v',c'); BGW counts valence
    # downward from the VBM, so those axes reverse.
    ref = (nk / 2.0) * np.transpose(W, (1, 0, 3, 2, 5, 4))[:, :, ::-1, :, ::-1, :]
    lhs = Kd - Kx

    off = ~np.eye(nk, dtype=bool)
    d = np.abs(lhs - ref)[off]
    rel = d.max() / np.abs(ref)[off].max()
    ok = rel <= TOL
    print(f"    nk = {nk};  Kd - Kx  vs  (N_k/2) * kernel")
    print(f"    {'PASS' if ok else 'FAIL'}  q != 0 ({off.sum()} pairs): max |diff| {d.max():.3e}"
          f"   max |ref| {np.abs(ref)[off].max():.3e}   rel {rel:.2e}")

    on = np.eye(nk, dtype=bool)
    d0 = np.abs(lhs - ref)[on]
    print(f"    ---   q = 0  ({on.sum()} pairs): max |diff| {d0.max():.3e}"
          f"   max |ref| {np.abs(ref)[on].max():.3e}")
    print(f"          q0_wing = {q0w}: " + ("should agree." if q0w == "zero"
          else "expected to differ by BKT's q=0 wing."))
    print("\n    " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
