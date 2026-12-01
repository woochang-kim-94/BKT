#!/usr/bin/env python3
"""Self-consistency checks on a Kexx tensor from calculation = "exchange_kernel".

Usage:  python3 kexx_selfcheck.py kexx.bkt.h5

This driver has no BerkeleyGW counterpart, so unlike every other case in the
suite there is nothing external to compare against. What it does have is
symmetry, and these two were established by measurement rather than assumed:

  hermiticity  Kexx(k,q,n1,n2,n3,n4) = conj Kexx(q,k,n3,n4,n1,n2)
               The kernel is Hermitian under exchanging the two pairs together
               with their momenta. Holds at 5e-15 -- the loosest of the two
               because the two sides come from different form factors.

  pairconj     Kexx(k,q,n1,n2,n3,n4) = conj Kexx(k,q,n2,n1,n4,n3)
               Conjugating both band pairs at once, which follows from
               M_ab(G) = conj M_ba(-G) and the reality of v. Machine precision.

Note what these do NOT catch: any error that respects both symmetries, an
overall scale among them. They are a guard against a refactor silently breaking
the driver, not a validation of its physics. The golden check in
tests/regression.py is what pins the actual numbers.
"""
import sys
import h5py
import numpy as np

TOL = 1e-12


def main(path="kexx.bkt.h5"):
    with h5py.File(path) as f:
        a = f["Kexx"][...]
    A = a[..., 0] + 1j * a[..., 1]
    nk, nq, nb = A.shape[0], A.shape[1], A.shape[2]
    print(f"    nk = {nk}, nq = {nq}, nb = {nb};  |Kexx|max {np.abs(A).max():.6e}"
          f"   Frobenius {np.linalg.norm(A):.10e}")
    if not np.isfinite(A).all():
        print("    FAIL  finite    tensor contains non-finite entries   rel 1.0")
        return 1
    scale = max(np.abs(A).max(), 1e-300)
    ok = True
    for name, B in (("hermiticity", np.transpose(A.conj(), (1, 0, 4, 5, 2, 3))),
                    ("pairconj",    np.transpose(A.conj(), (0, 1, 3, 2, 5, 4)))):
        d = np.abs(A - B).max()
        rel = d / scale
        good = rel <= TOL
        ok &= good
        print(f"    {'PASS' if good else 'FAIL'}  {name:12s} max |diff| {d:.3e}   rel {rel:.2e}")
    print("\n    " + ("KEXX SELF-CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
