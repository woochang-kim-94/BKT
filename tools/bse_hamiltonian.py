#!/usr/bin/env python3
"""Assemble and diagonalise the Bethe-Salpeter Hamiltonian from BKT kernels.

    python3 tools/bse_hamiltonian.py bkt.inp --kx kx.bkt.h5 --kd kd.bkt.h5

The kernels carry no band-structure information, so the BKT input file used for
the kernel run is what ties them back to the mean field: it supplies the prefix,
the band window and the k-point list, in that order.  Everything else is read
out of the kernel files themselves and cross-checked against it.

In the Tamm-Dancoff approximation the Hamiltonian in the electron-hole basis
S = (k, v, c) is

    H_SS' = (E_ck - E_vk) delta_SS' + (1/N_k) [ f_x K^x_SS' - K^d_SS' ]

with f_x = 1 for spinors (the spin sum is already inside the band index), 2 for
a spin-unpolarised singlet and 0 for a triplet.  The 1/N_k is the Brillouin-zone
normalisation, which belongs here and not in the kernel -- BKT's K^x and K^d are
deliberately stored without it.  The sign convention was fixed against an
explicit BerkeleyGW absorption.x run: the two alternatives a reader might guess
(dropping the exchange, or 2K^x - K^d for a spinor) miss by 0.3 and 0.4 eV,
so it is not a matter of taste.

Eigenvalues come from the Quantum ESPRESSO XML by default; --eqp reads a
BerkeleyGW eqp.dat instead, which is how a GW-corrected spectrum is obtained.
"""
import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np

HARTREE = 27.211386245988
RYDBERG = 13.605693122994


# ----------------------------------------------------------------- input file

def read_bkt_input(path):
    """The subset of BKT's input grammar this tool needs."""
    cfg, kpts, nk = {}, [], None
    with open(path) as fh:
        lines = fh.readlines()
    i = 0
    while i < len(lines):
        raw = lines[i].split("#")[0].strip()
        i += 1
        if not raw:
            continue
        if raw.upper().startswith("K_POINTS"):
            unit = raw.split()[1].lower() if len(raw.split()) > 1 else "crystal"
            if unit != "crystal":
                raise SystemExit(f"{path}: K_POINTS {unit} is not supported, use crystal")
            nk = int(lines[i].split("#")[0]); i += 1
            while len(kpts) < nk:
                row = lines[i].split("#")[0].split(); i += 1
                if row:
                    kpts.append([float(x) for x in row[:3]])
            continue
        if raw.upper().startswith("CELL_PARAMETERS"):
            i += 3
            continue
        if "=" not in raw:
            continue
        k, v = (s.strip() for s in raw.split("=", 1))
        cfg[k] = v.strip().strip('"').strip("'")
    if nk is None:
        raise SystemExit(f"{path}: no K_POINTS block; the k-list is needed to "
                         "attach eigenvalues to the kernel's k-axis")
    return cfg, np.array(kpts)


def band_range(cfg, key):
    if key not in cfg:
        raise SystemExit(f"input file has no `{key}`")
    lo, hi = (int(x) for x in cfg[key].split()[:2])
    return lo, hi


def finiteq_diagonal(el, kpts, Q, vlo, vhi, clo, chi):
    """BSE diagonal dE[k,v,c] = E_c(k+Q) - E_v(k), flattened to the S index.

    This is the convention-critical piece of a finite-Q assembly (formalism
    11.1: BKT labels a transition by its VALENCE k; the conduction state sits
    at k+Q, located on the same k-list modulo a reciprocal vector). el is
    (nk, nb) in Hartree ALREADY reordered to kpts; Q is crystal coordinates;
    band bounds are 1-based inclusive, as from band_range. Q must be
    commensurate with the k-list or this raises.
    """
    kpts = np.asarray(kpts)
    nk = len(kpts)
    Q = np.asarray(Q, dtype=float).reshape(-1)[:kpts.shape[1]]
    idx = np.empty(nk, dtype=int)
    for i in range(nk):
        d = kpts - (kpts[i] + Q)
        hit = np.where(np.all(np.abs(d - np.round(d)) < 1e-6, axis=1))[0]
        if len(hit) != 1:
            raise SystemExit(f"exciton Q {Q} is not commensurate with the "
                             f"k-list (k index {i})")
        idx[i] = hit[0]
    dE = (el[idx][:, clo - 1:chi][:, None, :]
          - el[:, vlo - 1:vhi][:, :, None])
    return dE.reshape(-1)


# ------------------------------------------------------------------ mean field

def eigenvalues_from_qe(save_dir, kpts_want):
    """KS eigenvalues (Hartree) from data-file-schema.xml, reordered to kpts_want."""
    xml = os.path.join(save_dir, "data-file-schema.xml")
    if not os.path.exists(xml):
        raise SystemExit(f"{xml} not found; pass --eqp or --el-from instead")
    root = ET.parse(xml).getroot()
    alat = float(root.find(".//atomic_structure").get("alat"))
    cell = root.find(".//cell")
    avec = np.array([[float(x) for x in cell.find(t).text.split()]
                     for t in ("a1", "a2", "a3")])
    kc, el = [], []
    for ks in root.find(".//band_structure").findall("ks_energies"):
        kc.append([float(x) for x in ks.find("k_point").text.split()])
        el.append([float(x) for x in ks.find("eigenvalues").text.split()])
    # k_point is cartesian in 2 pi / alat; b_i . a_j = 2 pi makes this the
    # crystal coordinate directly.
    kcry = np.array(kc) @ avec.T / alat
    return np.array(el), match_kpoints(kcry, kpts_want, xml)


def eigenvalues_from_h5(path, kpts_want):
    """KS eigenvalues (Hartree) from a BerkeleyGW mf_header (bsemat.h5, WFN.h5)."""
    with h5py.File(path) as f:
        el = f["mf_header/kpoints/el"][...]      # (ns, nk, nb), Rydberg
        kcry = f["mf_header/kpoints/rk"][...]
        if el.shape[0] != 1:
            raise SystemExit(f"{path}: nspin = {el.shape[0]}, only 1 is supported")
    return el[0] * RYDBERG / HARTREE, match_kpoints(kcry, kpts_want, path)


def eigenvalues_from_eqp(path, kpts_want, nb):
    """Quasiparticle energies (Hartree) from a BerkeleyGW eqp.dat.

    Blocks of `kx ky kz nband`, then `spin band emf eqp` rows in eV.  Bands
    absent from the file are left as NaN and will be caught if the window
    needs them.
    """
    el = np.full((len(kpts_want), nb), np.nan)
    kcry, blocks, cur = [], [], None
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) == 4 and "." in t[0]:
                cur = []
                kcry.append([float(x) for x in t[:3]])
                blocks.append(cur)
            elif len(t) == 4 and cur is not None:
                cur.append((int(t[1]), float(t[3])))
    order = match_kpoints(np.array(kcry), kpts_want, path)
    for out, src in enumerate(order):
        for band, e in blocks[src]:
            if band <= nb:
                el[out, band - 1] = e / HARTREE
    return el, np.arange(len(kpts_want))


def match_kpoints(have, want, what):
    """Permutation taking `have` onto `want`, matching modulo a reciprocal vector."""
    order = np.empty(len(want), dtype=int)
    for i, q in enumerate(want):
        d = have - q
        d -= np.round(d)
        j = int(np.argmin(np.abs(d).sum(1)))
        if np.abs(d[j]).max() > 1e-6:
            raise SystemExit(
                f"k-point {q} from the input file has no match in {what} "
                f"(closest is off by {np.abs(d[j]).max():.2e}). The kernel and the "
                "eigenvalues would be attached to different k-points.")
        order[i] = j
    if len(set(order.tolist())) != len(order):
        raise SystemExit(f"{what}: two input k-points matched the same entry")
    return order


# --------------------------------------------------------------------- kernels

def read_kernel(path, name):
    with h5py.File(path) as f:
        if name not in f:
            raise SystemExit(f"{path}: no dataset `{name}`")
        d = f[name]
        a = d[...]
        meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in d.attrs.items()}
    if a.shape[-1] != 2 or a.ndim != 7:
        raise SystemExit(f"{path}: unexpected shape {a.shape}, want (k,k,v,c,v,c,2)")
    return a[..., 0] + 1j * a[..., 1], meta


def to_matrix(K):
    """(k1,k2,v,c,vp,cp) -> (S,S') with S = (k,v,c) ordered k slowest, c fastest."""
    nk, _, nv, nc = K.shape[:4]
    n = nk * nv * nc
    return np.transpose(K, (0, 2, 3, 1, 4, 5)).reshape(n, n)


# ------------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="the BKT input file used for the kernel run")
    p.add_argument("--kx", default="kx.bkt.h5")
    p.add_argument("--kd", default="kd.bkt.h5")
    p.add_argument("--spin", choices=["auto", "spinor", "singlet", "triplet"], default="auto",
                   help="exchange multiplicity; auto takes spinor from noncolin, else singlet")
    p.add_argument("--eqp", help="BerkeleyGW eqp.dat, in place of the KS eigenvalues")
    p.add_argument("--el-from", help="take eigenvalues from a BerkeleyGW mf_header (bsemat.h5)")
    p.add_argument("--scissor", type=float, default=0.0, help="rigid shift of the gap, eV")
    p.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    p.add_argument("-o", "--output", default="hbse.h5")
    p.add_argument("--dat", default="eigenvalues.dat", help="BerkeleyGW-style text output")
    p.add_argument("--no-save-h", action="store_true", help="store only the spectrum")
    p.add_argument("--compare", help="a BerkeleyGW eigenvalues.dat to report against")
    a = p.parse_args()

    cfg, kpts = read_bkt_input(a.input)
    nk = len(kpts)

    Kx, mx = read_kernel(a.kx, "Kx")
    Kd, md = read_kernel(a.kd, "Kd")
    if Kx.shape != Kd.shape:
        raise SystemExit(f"K^x {Kx.shape} and K^d {Kd.shape} disagree")
    if Kx.shape[0] != nk:
        raise SystemExit(f"kernels hold {Kx.shape[0]} k-points, the input file lists {nk}")
    nv, nc = Kx.shape[2], Kx.shape[3]
    n = nk * nv * nc

    vlo, vhi = band_range(cfg, "val_bands")
    clo, chi = band_range(cfg, "cond_bands")
    for tag, got, want in (("val_band_min", mx.get("val_band_min"), vlo),
                           ("cond_band_min", mx.get("cond_band_min"), clo)):
        if got is not None and int(got) != want:
            raise SystemExit(f"{a.kx}: {tag} = {got}, input file says {want}")
    if (vhi - vlo + 1, chi - clo + 1) != (nv, nc):
        raise SystemExit(f"input window is {vhi-vlo+1}v x {chi-clo+1}c, "
                         f"kernels are {nv}v x {nc}c")

    noncolin = str(cfg.get("noncolin", "false")).lower() in ("true", "t", "1", ".true.")
    spin = a.spin if a.spin != "auto" else ("spinor" if noncolin else "singlet")
    fx = {"spinor": 1.0, "singlet": 2.0, "triplet": 0.0}[spin]

    # --- mean field -------------------------------------------------------
    if a.eqp:
        el, order = eigenvalues_from_eqp(a.eqp, kpts, chi)
        src = a.eqp
    elif a.el_from:
        el, order = eigenvalues_from_h5(a.el_from, kpts)
        src = a.el_from
    else:
        src = f"{cfg.get('prefix','pwscf')}.save"
        el, order = eigenvalues_from_qe(src, kpts)
    el = el[order]
    if el.shape[1] < chi:
        raise SystemExit(f"{src} holds {el.shape[1]} bands, the window needs {chi}")
    Ev, Ec = el[:, vlo - 1:vhi], el[:, clo - 1:chi]
    if not np.isfinite(Ev).all() or not np.isfinite(Ec).all():
        raise SystemExit(f"{src} is missing bands inside the window {vlo}..{chi}")
    dE = (Ec[:, None, :] - Ev[:, :, None]).reshape(n)      # (k,v,c) -> S
    if a.scissor:
        dE = dE + a.scissor / HARTREE

    # --- assemble ---------------------------------------------------------
    H = (fx * to_matrix(Kx) - to_matrix(Kd)) / nk
    anti = np.abs(H - H.conj().T).max()
    scale = np.abs(H).max()
    H = 0.5 * (H + H.conj().T)                  # Hermitian by construction in TDA
    H[np.diag_indices(n)] += dE

    print(f"  input       {a.input}")
    print(f"  kernels     {a.kx}, {a.kd}   ({nk} k x {nv} v x {nc} c -> {n} transitions)")
    print(f"  bands       val {vlo}..{vhi}, cond {clo}..{chi}")
    print(f"  eigenvalues {src}")
    print(f"  spin        {spin}  (exchange multiplicity {fx:g})")
    print(f"  direct gap  {dE.min()*HARTREE:.6f} .. {dE.max()*HARTREE:.6f} eV")
    print(f"  kernel      |K| max {scale:.3e} Ha, antihermitian part {anti:.3e} "
          f"(rel {anti/max(scale,1e-300):.2e}), symmetrised")

    # --- diagonalise ------------------------------------------------------
    if a.backend == "cupy":
        try:
            import cupy as cp
            w = cp.asnumpy(cp.linalg.eigvalsh(cp.asarray(H)))
        except Exception as e:
            raise SystemExit(
                f"--backend cupy failed: {type(e).__name__}: {e}\n"
                "cupy needs a GPU node and a CUDA runtime matching how it was built "
                "(the cusolver load is lazy, so this can surface at the solve rather "
                "than at import). Run under srun on a GPU node, or drop --backend "
                "cupy -- numpy diagonalises these matrices in well under a second "
                "up to a few thousand transitions.")
    else:
        w = np.linalg.eigvalsh(H)
    w = np.sort(w) * HARTREE

    print(f"  lowest      {'  '.join(f'{x:.6f}' for x in w[:min(6,n)])} eV")
    if a.scissor:
        print(f"  scissor     {a.scissor:+.4f} eV applied to every transition")
    print(f"  binding     {(dE.min()*HARTREE - w[0]):.6f} eV  (lowest transition - lowest exciton)")

    # --- write ------------------------------------------------------------
    with h5py.File(a.output, "w") as f:
        g = f.create_group("bse_header")
        g["nk"], g["nv"], g["nc"] = nk, nv, nc
        g["val_band_min"], g["cond_band_min"] = vlo, clo
        g["exchange_multiplicity"] = fx
        g["kpts"] = kpts
        g["transition_energies"] = dE * HARTREE
        f["eigenvalues"] = w
        f["eigenvalues"].attrs["units"] = "eV"
        if not a.no_save_h:
            f.create_dataset("H", data=np.stack([H.real, H.imag], -1))
            f["H"].attrs["units"] = "Hartree"
            f["H"].attrs["axes"] = "S, Sp, reim  with S = (k, v, c), c fastest"
        f.attrs["spin"] = spin
        f.attrs["formula"] = ("H = (E_c - E_v) delta + (1/N_k) "
                              "[ f_x K^x - K^d ], Tamm-Dancoff")
    print(f"  wrote       {a.output}")

    if a.dat:
        with open(a.dat, "w") as f:
            f.write(f"# neig  = {n:8d}\n")
            f.write(f"# spin, exchange multiplicity = {spin} {fx:g}\n")
            f.write("# dipoles are not computed by this tool; the columns "
                    "BerkeleyGW puts here are omitted\n")
            f.write("#       eig (eV)\n")
            for x in w:
                f.write(f" {x: .8E}\n")
        print(f"  wrote       {a.dat}")

    if a.compare:
        ref = np.sort(np.loadtxt(a.compare)[:, 0])
        if len(ref) != n:
            print(f"  compare     {a.compare} holds {len(ref)} eigenvalues, we have {n}")
        else:
            d = np.abs(w - ref)
            print(f"  compare     vs {a.compare}: max |diff| {d.max():.3e} eV, "
                  f"lowest {abs(w[0]-ref[0]):.3e} eV")
    return 0


if __name__ == "__main__":
    sys.exit(main())
