#!/usr/bin/env python3
"""Fold a unit-cell eps^-1 into supercell representation, as a sparse matrix.

    python3 fold_epsmat.py bkt.inp epsmat.h5 eps0mat.h5 -q qpts_sc.txt -o w.bkt.h5

The supercell q-grid is supplied by the caller, not invented here. It fixes the
convention ([0,1) or [-1/2,1/2), whichever you use elsewhere) and, more
importantly, it has to be the grid the kernel will actually fold its k1 - k2
onto. What this script does instead is CHECK that the grid you gave, the
transform M, and the q-points inside epsmat.h5 are mutually consistent: every
unit-cell q must belong to exactly one supercell q, and every supercell q must
collect exactly det(M) of them. A silent disagreement there would put screening
at the wrong momentum with no other symptom.

The unit cell and the supercell are related by an integer transform A = M a
(rows = lattice vectors). A pristine reciprocal vector with unit-cell Miller
index m then sits at supercell Miller index M m, and a supercell momentum maps
back as q_uc = M^-1 q_sc.

For a pristine crystal described in a supercell, eps^-1_sc(q_sc; G, G') is
nonzero only when G - G' is a UNIT-CELL reciprocal vector, so it is block
diagonal over the det(M) cosets of G_sc modulo M Z^3 -- and each block is
eps^-1_uc at its own unit-cell momentum. This assembles all det(M) blocks into
one matrix per supercell q and writes it in compressed sparse row form, indexed
by offsets into the SUPERCELL FFT box.

That last point is what keeps the consumer simple: the matrix is addressed in
the same index space as a form factor, so applying it is a plain sparse
matrix-vector product with no gather, no lattice arithmetic, and no knowledge of
where the screening came from. M = identity is the ordinary non-folded case and
goes through the same path.

Verified against a directly-computed supercell eps^-1: see PROGRESS.md,
2026-09-10 (WS2 sqrt7 x sqrt7, all 478 supercell G-vectors placed, agreement at
the DFT discretisation floor).
"""
import argparse, re, sys
import numpy as np
import h5py

BOHR = 1.8897261254578281   # Angstrom -> Bohr


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------
def read_bkt_inp(path):
    """Pull the supercell lattice (Bohr) and FFT grid out of a BKT input file.

    Read from BKT's own input rather than taken as arguments, so the folded file
    cannot silently disagree with the box the kernel will use it in.
    """
    txt = open(path).read()
    def key(k, cast=int):
        m = re.search(rf"^\s*{k}\s*=\s*([^\s#!]+)", txt, re.M)
        if not m:
            raise SystemExit(f"{path}: '{k}' not found")
        return cast(m.group(1))
    grid = np.array([key("nr1"), key("nr2"), key("nr3")], dtype=np.int64)

    m = re.search(r"^\s*CELL_PARAMETERS\s+(\w+)\s*$", txt, re.M)
    if not m:
        raise SystemExit(f"{path}: no CELL_PARAMETERS block")
    unit = m.group(1).lower()
    rows = txt[m.end():].strip().splitlines()[:3]
    avec = np.array([[float(x) for x in r.split()[:3]] for r in rows])
    if unit.startswith("ang"):
        avec *= BOHR
    elif not unit.startswith("bohr"):
        raise SystemExit(f"{path}: unsupported CELL_PARAMETERS unit '{unit}'")
    return avec, grid


def read_qpts(path):
    """Supercell q-grid: one crystal-coordinate q per line."""
    qs = []
    for line in open(path):
        line = line.split("#")[0].split("!")[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) == 1:            # a bare count line, as in epsilon.inp
            continue
        qs.append([float(x) for x in f[:3]])
    if not qs:
        raise SystemExit(f"{path}: no q-points found")
    return np.array(qs)


def read_uc(eps_path, eps0_path):
    """The unit-cell eps^-1 headers, both files concatenated, with q0 stored as q = 0.

    The matrices are not read here: a moire fold has ~10^4 unit-cell q-points, so
    each is read when its supercell q is assembled (read_mat); "src" says where.
    """
    out = {"q": [], "mil": [], "src": [], "is_q0": [], "avec": None, "icutv": None,
           "q0len": 0.0}
    for path, is0 in ((eps_path, 0), (eps0_path, 1)):
        if path is None:
            continue
        with h5py.File(path, "r") as f:
            if f["eps_header/params/matrix_type"][()] != 0:
                raise SystemExit(f"{path}: expected matrix_type 0 (inverse dielectric)")
            if f["eps_header/freqs/nfreq"][()] != 1:
                raise SystemExit(f"{path}: only static screening is supported")
            icutv = int(f["eps_header/params/icutv"][()])
            if out["icutv"] is None:
                out["icutv"] = icutv
            elif out["icutv"] != icutv:
                raise SystemExit("epsmat and eps0mat disagree on icutv")
            avec = f["mf_header/crystal/avec"][:] * f["mf_header/crystal/alat"][()]
            if out["avec"] is None:
                out["avec"] = avec
            elif not np.allclose(out["avec"], avec, atol=1e-8):
                raise SystemExit("epsmat and eps0mat disagree on the lattice")
            nmtx = f["eps_header/gspace/nmtx"][:]
            gind = f["eps_header/gspace/gind_eps2rho"][:]
            comp = f["mf_header/gspace/components"][:]
            qpts = f["eps_header/qpoints/qpts"][:]
            for iq in range(len(qpts)):
                n = int(nmtx[iq])
                out["src"].append((path, iq, n))
                out["mil"].append(comp[gind[iq, :n] - 1].astype(np.int64))
                # eps0mat lives at a small shifted q but its G-sphere is centred
                # on zero, so the momentum that matters downstream is exactly 0.
                # |q0| itself is kept: the q=0 Brillouin-zone average needs it to
                # fit the model epsilon, and storing q = 0 would lose it.
                if is0:
                    b = 2.0*np.pi*np.linalg.inv(avec).T
                    out["q0len"] = float(np.linalg.norm(qpts[iq] @ b))
                out["q"].append(np.zeros(3) if is0 else qpts[iq].copy())
                out["is_q0"].append(is0)
    return out


def read_mat(files, src):
    """eps^-1 of one unit-cell q, (n, n) complex, rows = G, cols = G'."""
    path, iq, n = src
    blk = files[path]["mats/matrix"][iq, 0, 0, :n, :n, :]
    # write_matrix.f90 stores [col][row]; transpose once, here.
    return (blk[..., 0] + 1j * blk[..., 1]).T

# --------------------------------------------------------------------------
# the transform
# --------------------------------------------------------------------------
def derive_M(a_uc, a_sc):
    """M with A = M a, derived from the two lattices and checked, never assumed."""
    Md = a_sc @ np.linalg.inv(a_uc)
    M = np.rint(Md).astype(np.int64)
    dev = np.abs(Md - M).max()
    if dev > 1e-6:
        raise SystemExit(
            "the BKT lattice is not an integer supercell of the one in epsmat.h5\n"
            f"  A a^-1 =\n{np.array2string(Md, precision=5)}\n"
            f"  worst deviation from an integer = {dev:.3e}")
    det = int(round(np.linalg.det(M)))
    if det == 0:
        raise SystemExit("the supercell transform M is singular")
    ratio = abs(np.linalg.det(a_sc) / np.linalg.det(a_uc))
    if abs(ratio - abs(det)) > 1e-4 * ratio:
        raise SystemExit(f"|det M| = {abs(det)} disagrees with the cell-volume "
                         f"ratio {ratio:.6f}; the two files are inconsistent")
    return M, abs(det)


def fold(q):
    """Fold a crystal-coordinate momentum into [-1/2, 1/2)."""
    return q - np.rint(q)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bkt_inp", help="BKT input file (supercell lattice + FFT grid)")
    ap.add_argument("epsmat", help="unit-cell epsmat.h5")
    ap.add_argument("eps0mat", nargs="?", default=None, help="unit-cell eps0mat.h5")
    ap.add_argument("-q", "--qpts", required=True,
                    help="supercell q-grid, crystal coords, one q per line "
                         "(a bare count line and #/! comments are skipped)")
    ap.add_argument("-o", "--out", default="w.bkt.h5")
    args = ap.parse_args()

    a_sc, grid = read_bkt_inp(args.bkt_inp)
    uc = read_uc(args.epsmat, args.eps0mat)
    M, detM = derive_M(uc["avec"], a_sc)
    nfft = int(np.prod(grid))
    print(f"M =\n{M}\ndet M = {detM}    supercell FFT box = {tuple(grid)} ({nfft} points)")
    print(f"unit-cell q-points: {len(uc['q'])}")

    qsc = read_qpts(args.qpts)
    print(f"supercell q-grid supplied: {len(qsc)} points from {args.qpts}")

    # --- consistency of (given grid, M, epsmat q-list) ----------------------
    # Assign each unit-cell q to the supercell q it belongs to: M q_uc - q_sc
    # must be a reciprocal vector. Then demand a clean partition both ways.
    groups = {i: [] for i in range(len(qsc))}
    unassigned = []
    for j, q in enumerate(uc["q"]):
        d = (M @ q)[None, :] - qsc
        hits = np.flatnonzero((np.abs(d - np.rint(d)) <= 1e-6).all(axis=1)).tolist()
        if len(hits) == 0:
            unassigned.append(j)
        elif len(hits) > 1:
            raise SystemExit(f"unit-cell q {j} = {uc['q'][j]} matches {len(hits)} supercell "
                             f"q-points; the supplied grid has duplicates modulo a "
                             f"reciprocal vector")
        else:
            groups[hits[0]].append(j)
    if unassigned:
        ex = ", ".join(str(np.round(uc["q"][j], 6)) for j in unassigned[:4])
        raise SystemExit(
            f"{len(unassigned)} of {len(uc['q'])} unit-cell q-points do not fold onto any "
            f"supplied supercell q: {ex}{' ...' if len(unassigned) > 4 else ''}\n"
            "  The q-grid, the supercell transform, or the epsilon q-list disagree.")
    bad = {i: len(v) for i, v in groups.items() if len(v) != detM}
    if bad:
        lines = "\n".join(f"    q{i} = {np.round(qsc[i],6)} collected {n}, expected {detM}"
                           for i, n in list(bad.items())[:6])
        raise SystemExit(
            f"{len(bad)} supercell q-points did not collect det(M) = {detM} unit-cell "
            f"q-points:\n{lines}\n"
            "  Either the unit-cell epsilon is missing q-points (it needs the full "
            "unfolding of the supercell grid), or M is not the transform relating them.")
    print(f"  check: every unit-cell q lands on exactly one supercell q, "
          f"and every supercell q collects exactly {detM}")

    order = list(range(len(qsc)))
    with h5py.File(args.out, "w") as f:
        h = f.create_group("header")
        h["version"] = 1
        h["M"] = M
        h["detM"] = detM
        h["avec_sc"] = a_sc                 # Bohr; BKT must check this
        h["FFTgrid"] = grid
        h["nq"] = len(order)
        # The truncation the screening was built with. The kernel must apply the
        # same one to v, and cannot tell on its own that it has not.
        h["icutv"] = uc["icutv"]
        # |q0| in Bohr^-1, for the model-epsilon fit of the q=0 average
        h["q0len"] = uc["q0len"]
        h["source"] = np.bytes_(f"{args.epsmat} {args.eps0mat or ''}".strip())
        qs, isq0, nnzs = [], [], []

        files = {p: h5py.File(p, "r") for p in {s[0] for s in uc["src"]}}
        for iq, key in enumerate(order):
            members = groups[key]
            q_sc = qsc[key]                      # the caller's convention, verbatim
            offs, blocks = [], []            # per member: sorted FFT offsets, block in that order
            for j in members:
                mil, q_uc = uc["mil"][j], uc["q"][j]
                # supercell Miller index of each unit-cell G:
                #   n = M (q_uc + m) - q_sc          (integer by construction)
                nsc = np.rint((mil + q_uc) @ M.T - q_sc).astype(np.int64)
                bad = np.abs(((mil + q_uc) @ M.T - q_sc) - nsc).max()
                if bad > 1e-6:
                    raise SystemExit(f"q {iq}: non-integer supercell Miller index ({bad:.2e})")
                if (np.abs(nsc) > grid[None, :] // 2).any():
                    raise SystemExit(
                        f"q {iq}: a unit-cell G lands outside the supercell FFT box. "
                        "The screened cutoff exceeds what this grid holds -- raise "
                        "ecutrho in the supercell run or lower epsilon_cutoff.")
                off = ((nsc % grid) * np.array([grid[1] * grid[2], grid[2], 1])).sum(1)
                perm = np.argsort(off, kind="stable")
                offs.append(off[perm])
                blocks.append(read_mat(files, uc["src"][j])[np.ix_(perm, perm)])

            # CSR over the union of the blocks: the cosets are disjoint, so every
            # row holds exactly the (sorted) columns of its own block.
            row_off = np.concatenate(offs)
            if len(np.unique(row_off)) != len(row_off):
                raise SystemExit(f"q {iq}: two unit-cell G-vectors share one supercell FFT "
                                 "offset (overlapping cosets or aliasing in the box)")
            blk_of = np.repeat(np.arange(len(offs)), [len(o) for o in offs])
            loc = np.concatenate([np.arange(len(o)) for o in offs])
            srt = np.argsort(row_off, kind="stable")
            rows = row_off[srt]
            rowptr = np.zeros(len(rows) + 1, dtype=np.int64)
            rowptr[1:] = np.cumsum([len(offs[b]) for b in blk_of[srt]])
            cols = np.concatenate([offs[b] for b in blk_of[srt]])
            vals = np.concatenate([blocks[b][i] for b, i in zip(blk_of[srt], loc[srt])])

            g = f.create_group(f"mats/q{iq}")
            g["rows"] = rows; g["rowptr"] = rowptr; g["cols"] = cols
            g["vals"] = np.stack([vals.real, vals.imag], axis=-1)
            qs.append(q_sc); isq0.append(int(any(uc["is_q0"][j] for j in members)))
            nnzs.append(len(cols))
            print(f"  q{iq:<3d} = ({q_sc[0]:9.6f} {q_sc[1]:9.6f} {q_sc[2]:9.6f})  "
                  f"{len(members)} uc blocks  {len(rows)} rows  {len(cols)} nnz  "
                  f"fill {len(cols)/len(rows)**2:6.2%}")
        for h5 in files.values():
            h5.close()
        p = f.create_group("qpoints")
        p["qpts"] = np.array(qs); p["is_q0"] = np.array(isq0, np.int64)
        p["nnz"] = np.array(nnzs, np.int64)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
