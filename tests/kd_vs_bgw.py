#!/usr/bin/env python3
"""Compare a BKT BSE direct kernel against BerkeleyGW's mats/{head,wing,body}.

Usage:  python3 kd_vs_bgw.py kd.bkt.h5 bsemat.h5 epsmat.h5

BKT writes the honest regions of W. BerkeleyGW does not, so the conversion
happens here rather than in BKT:

  body   exact on both sides            ->  Kd_body = (4 pi / Omega) * mats/body
  wing   BGW scales it by |qtilde| for icutv = 0 (mtxel_kernel.f90:1027), and
         restores it at assembly with `oneoverq`
         ->  Kd_wing = (4 pi / Omega) * mats/wing / |qtilde|
  head   BGW replaces W(0,0) by 1.0 for semiconductor screening
         (mtxel_kernel.f90:399), so mats/head is only the form factor product
         ->  Kd_head = (4 pi / Omega) * mats/head * eps^-1(0,0) / |qtilde|^2

q = 0 is reported separately: there BerkeleyGW zeroes BOTH wings on the
argument that eps^-1(0,G') ~ |q|, while BKT computing uniformly retains a
nonzero left wing. That is a known convention difference, not a bug, and
keeping the regions separate is what makes it visible instead of contaminating
the total.
"""
import sys
import numpy as np
import h5py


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

TOL = 1e-7


def _attr(dset, name):
    v = dset.attrs.get(name, b"?")
    return v.decode() if isinstance(v, bytes) else str(v)


def main(kd_path="kd.bkt.h5", bse_path="bsemat.h5", eps_path="epsmat.h5"):
    with h5py.File(kd_path) as f:

        get = lambda n: f[n][..., 0] + 1j * f[n][..., 1]
        q0w = _attr(f["Kd"], "q0_wing")
        bh, bw, bb = get("Kd_head"), get("Kd_wing"), get("Kd_body")
    with h5py.File(bse_path) as f:
        m = lambda n: (f[f"mats/{n}"][..., 0] + 1j * f[f"mats/{n}"][..., 1])
        gh, gw, gb = m("head"), m("wing"), m("body")
        Om = f["mf_header/crystal/celvol"][()]
        kpts = f["bse_header/kpoints/kpts"][...]
        inv = bkt_to_bgw_k_permutation(f, bh.shape[0])
    if inv is not None:
        # convert BKT's valence-k labels to BGW's conduction-k labels; all
        # downstream q = kpts[a] - kpts[b] arithmetic is then in BGW labels
        bh, bw, bb = (a[inv][:, inv] for a in (bh, bw, bb))
        print("    finite Q: BKT k-axes permuted to BGW labels (k -> k+Q)")
    with h5py.File(eps_path) as f:
        qp = f["eps_header/qpoints/qpts"][...]
        ei = f["mats/matrix"][...]
        bdot = f["mf_header/crystal/bdot"][...]
        gind = f["eps_header/gspace/gind_eps2rho"][...]
        comp = f["mf_header/gspace/components"][...]
        nmtx = f["eps_header/gspace/nmtx"][...]
        icutv = int(f["eps_header/params/icutv"][()])
        avec = f["mf_header/crystal/avec"][...] * f["mf_header/crystal/alat"][()]

    nk = bh.shape[0]
    pref = 4 * np.pi / Om
    # BGW (kp,k,cp,c,vp,v), valence counted down from the VBM -> reverse those axes
    to_bkt = lambda a: np.transpose(a[:, :, :, :, ::-1, ::-1], (1, 0, 5, 3, 4, 2))
    GH, GW, GB = to_bkt(gh), to_bkt(gw), to_bkt(gb)

    # Match k-k' to a stored q MODULO a reciprocal vector, and then use the
    # STORED q for |q|^2 and for eps^-1(0,0). Both matter: epsilon q-lists come
    # in [0,1) as well as [-1/2,1/2), and (0,2/3,0) and (0,-1/3,0) differ by a
    # reciprocal vector but are different physical vectors -- so "head" means a
    # different element in each convention, and |q| differs too. Matching by
    # nearest value instead silently picks a wrong q and produces a reference
    # that is not close to anything.
    zc = 0.5 * np.linalg.norm(avec[2])            # BerkeleyGW's pi/sqrt(bdot_33)
    qt2 = np.zeros((nk, nk))
    e00 = np.zeros((nk, nk), dtype=complex)
    v00 = np.zeros((nk, nk))
    for a in range(nk):
        for b in range(nk):
            q = kpts[a] - kpts[b]
            t = q - np.round(q)               # Brillouin-zone representative, exact
            if np.allclose(t, 0.0, atol=1e-8):
                continue                      # q = 0 lives in eps0mat, not here
            qt2[a, b] = t @ bdot @ t
            # Which stored matrix: match modulo a reciprocal vector, since
            # epsilon q-lists come in [0,1) as well as [-1/2,1/2).
            d = qp - t
            d -= np.round(d)
            j = int(np.argmin(np.abs(d).sum(1)))
            if np.abs(d[j]).max() > 1e-6:
                raise SystemExit(f"no stored q matches k{a}-k{b} = {q} modulo a "
                                 f"reciprocal vector; closest is {qp[j]}")
            # The head is the G that MINIMISES |q+G|, not G = 0. BerkeleyGW
            # sorts the epsilon G-vectors by |q+G|^2 (mtxel_kernel.f90: "the
            # epsilon space: vectors ig_eps sorted wrt |R(G+q)|^2"), so the head
            # is simply epsilon index 0 and its Miller index is gind_eps2rho[0].
            # The two agree only while q is inside the Wigner-Seitz cell; on a
            # hexagonal lattice the (-1/2,1/2] cell is a parallelogram whose
            # corners are not, and assuming G = 0 there rebuilds the head from
            # the wrong element of eps^-1 and the wrong Coulomb.
            i0 = 0
            e00[a, b] = ei[j, 0, 0, i0, i0, 0] + 1j * ei[j, 0, 0, i0, i0, 1]
            # The Coulomb belongs to the SAME vector as that eps^-1 element, so
            # it is v(q + G_head), not v(q). Built from the exact BZ vector t
            # rather than the file's q: stored q-lists carry nine digits and
            # v ~ |q+G|^-2 turns that into a 2e-9 bias, visible in the head and
            # nowhere else.
            mh = comp[gind[j, 0] - 1] + np.rint(qp[j] - t)
            th = t + mh
            qh2 = th @ bdot @ th
            v00[a, b] = 4.0 * np.pi / qh2
            if icutv != 0:                                # slab: 1 - exp(-|q_xy| zc)
                v00[a, b] *= 1.0 - np.exp(-np.sqrt(qh2) * zc)

    off = ~np.eye(nk, dtype=bool)
    # Both conversions depend on icutv, and the dependence is not cosmetic.
    #  head: for semiconductor screening BerkeleyGW stores W(0,0) = 1 whatever the
    #        truncation (mtxel_kernel.f90:530), so mats/head is the bare form-factor
    #        product and the Coulomb has to be put back -- as the TRUNCATED v, taken
    #        from the file's own vcoul rather than assumed to be 8 pi / |q|^2.
    #  wing: BerkeleyGW scales it by |q| only for TRUNC_NONE (mtxel_kernel.f90:1031);
    #        with truncation there is no such factor to undo.
    oneoverq = 1.0 / np.sqrt(qt2) if icutv == 0 else np.ones_like(qt2)
    with np.errstate(divide="ignore", invalid="ignore"):
        refs = {
            "body": pref * GB,
            "wing": pref * GW * oneoverq[:, :, None, None, None, None],
            "head": (GH * (e00 * v00 / Om)[:, :, None, None, None, None]),
        }
    ok = True
    print(f"    nk = {nk}, Omega = {Om:.4f} bohr^3;  q != 0 ({off.sum()} of {nk*nk} pairs)")
    for name, a in (("head", bh), ("wing", bw), ("body", bb)):
        d = np.abs(a - refs[name])[off]
        rel = d.max() / np.abs(refs[name])[off].max()
        ok &= rel <= TOL
        print(f"    {'PASS' if rel <= TOL else 'FAIL'}  {name:5s} max |diff| {d.max():.3e}"
              f"   rel {rel:.2e}")

    on = np.eye(nk, dtype=bool)
    print(f"\n    q = 0 ({on.sum()} pairs), reported not asserted:")
    for name, a, g in (("head", bh, GH), ("wing", bw, GW), ("body", bb, GB)):
        print(f"      {name:5s} max |BKT| {np.abs(a)[on].max():.3e}"
              f"   max |BGW stored| {np.abs(g)[on].max():.3e}")
    print(f"      q0_wing = {q0w}: " + ("BKT drops the q=0 wing, matching BerkeleyGW."
          if q0w == "zero" else
          "BKT keeps it -- this imports the q0 DIRECTION from epsilon.inp."))

    print("\n    " + ("ALL q != 0 CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
