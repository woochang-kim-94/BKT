#!/usr/bin/env python3
"""Compare a BKT BSE exchange kernel against BerkeleyGW's mats/exchange.

Usage:  python3 kx_vs_bgw.py kx.bkt.h5 bsemat.h5

Checks three things, from weakest to strongest:

  1. Frobenius norm of the whole tensor -- invariant under any index
     relabelling, so it needs no band mapping at all.
  2. Eigenvalues of K^x as a matrix in the transition index t = (v, c, k).
     K = A^dag diag(vbar) A is Hermitian, and both a basis change inside a
     degenerate subspace and a difference in band-index convention are
     unitary/permutation similarities -- so the spectrum is invariant under
     both. This is the check that survives Kramers doublets, where individual
     elements are not meaningful.
  3. Elementwise, using the explicit index mapping. BGW counts valence bands
     *downward* from the VBM and conduction *upward* from the CBM, so BKT's
     valence axes are reversed relative to it. Passing (3) as well as (2)
     confirms the mapping rather than merely being consistent with it.

Conversion (docs/conventions.pdf, section 8):  K^x [Hartree] = (4 pi / Omega) * mats/exchange

For this to agree, BKT must have been run with `bare_coulomb_cutoff` equal to
BGW's `ecutg` (bsemat.h5: bse_header/params/ecutg): BKT would otherwise sum the
whole FFT box out to ecutrho, while BGW truncates the exchange sum at ecutg.
"""
import sys
import numpy as np
import h5py

TOL_REL = 1e-10


def bkt_to_bgw_k_permutation(bse_file, nk):
    """BKT labels a finite-Q transition by its VALENCE k (formalism 11.1);
    BerkeleyGW labels it by its conduction k = k + Q. Returns idx such that
    arr[idx][:, idx] converts a BKT-labelled (k1, k2, ...) tensor to BGW
    labels, or None at Q = 0. Q_phys = -exciton_Q_shift: the header stores
    BGW's input vector, which is the negative of the COM momentum -- and it
    is stored UNVALIDATED by BerkeleyGW, so trust it only as far
    as the kernel run that wrote this file."""
    hdr = bse_file["bse_header/kpoints"]
    if "exciton_Q_shift" not in hdr:
        return None
    F = np.asarray(hdr["exciton_Q_shift"]).reshape(-1)[:3]
    if np.allclose(F, 0.0, atol=1e-9):
        return None
    kpts = np.asarray(hdr["kpts"])[:nk]
    sigma = np.empty(nk, dtype=int)   # sigma[i_bkt] = i_bgw
    for i in range(nk):
        d = kpts - (kpts[i] - F)      # k_bgw = k_bkt + Q = k_bkt - F
        hit = np.where(np.all(np.abs(d - np.round(d)) < 1e-6, axis=1))[0]
        if len(hit) != 1:
            raise SystemExit("finite-Q k-permutation is not a bijection; "
                             "Q incommensurate with the bsemat k-list?")
        sigma[i] = hit[0]
    inv = np.argsort(sigma)
    return inv


def main(kx_path="kx.bkt.h5", bse_path="bsemat.h5"):
    with h5py.File(kx_path) as f:
        d = f["Kx"]
        bkt = d[..., 0] + 1j * d[..., 1]           # (k1, k2, v, c, vp, cp)
        cutoff = float(d.attrs.get("bare_coulomb_cutoff_ry", 0.0))
    with h5py.File(bse_path) as f:
        a = f["mats/exchange"]
        bgw = a[..., 0] + 1j * a[..., 1]           # (kp, k, cp, c, vp, v)
        Om = f["mf_header/crystal/celvol"][()]
        ecutg = float(f["bse_header/params/ecutg"][()])
        inv = bkt_to_bgw_k_permutation(f, bkt.shape[0])
    if inv is not None:
        # convert BKT's valence-k labels to BGW's conduction-k labels
        bkt = bkt[inv][:, inv]
        print(f"    finite Q: BKT k-axes permuted to BGW labels (k -> k+Q)")

    nk, nv, nc = bkt.shape[0], bkt.shape[2], bkt.shape[3]
    print(f"    nk = {nk}, nv = {nv}, nc = {nc},  Omega = {Om:.4f} bohr^3")
    if abs(cutoff - ecutg) > 1e-8:
        print(f"    WARNING  BKT bare_coulomb_cutoff {cutoff} Ry != BGW ecutg {ecutg} Ry;"
              f" the two G-sums differ and will not agree")

    ref = (4 * np.pi / Om) * bgw
    ok = True

    fa, fb = np.linalg.norm(bkt), np.linalg.norm(ref)
    r = abs(fa / fb - 1.0)
    ok &= r <= TOL_REL
    print(f"    {'PASS' if r <= TOL_REL else 'FAIL'}  Frobenius ratio {fa/fb:.12f}  (|1-r| {r:.2e})")

    A = np.transpose(bkt, (0, 2, 3, 1, 4, 5)).reshape(nk * nv * nc, -1)
    B = np.transpose(ref, (1, 5, 3, 0, 4, 2)).reshape(nk * nv * nc, -1)
    ea = np.sort(np.linalg.eigvalsh((A + A.conj().T) / 2))
    eb = np.sort(np.linalg.eigvalsh((B + B.conj().T) / 2))
    rel = np.abs(ea - eb).max() / np.abs(eb).max()
    ok &= rel <= TOL_REL
    print(f"    {'PASS' if rel <= TOL_REL else 'FAIL'}  eigenvalues: max |diff| "
          f"{np.abs(ea-eb).max():.3e}, rel {rel:.2e}")

    m = np.transpose(ref[:, :, :, :, ::-1, ::-1], (1, 0, 5, 3, 4, 2))
    rel = np.abs(bkt - m).max() / np.abs(m).max()
    ok &= rel <= TOL_REL
    print(f"    {'PASS' if rel <= TOL_REL else 'FAIL'}  elementwise: max |diff| "
          f"{np.abs(bkt-m).max():.3e}, rel {rel:.2e}")

    print("\n    " + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
