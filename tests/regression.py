#!/usr/bin/env python3
"""Regression suite: run BKT on the reference cases and check it has not drifted.

    python3 tests/regression.py --data $BKT_REFDATA          # check existing outputs
    python3 tests/regression.py --data ... --run --srun "srun -n 9 -c 2"

Why this exists. Until the q=0 Brillouin-zone average landed, every number BKT
produced could be checked against BerkeleyGW at machine precision, and a mistake
showed up as an obvious failure. That is no longer true everywhere: the q=0 head
now agrees only to BerkeleyGW's Monte Carlo noise, and the features still to come
-- the q=0 wing, quasiparticle energies, the Hamiltonian -- produce objects
BerkeleyGW does not write in comparable form at all.

So the oracle has to be replaced by a record. The numbers below are what the code
produced when each feature was validated, with the commit that established them.
They are not tolerances anybody chose: they are measurements. A value that moves
by more than FACTOR is reported whether it moved up or down, because an
unexplained IMPROVEMENT is as much a signal as a degradation -- it usually means
the comparison stopped testing what it used to.
"""
import argparse, json, os, re, shutil, subprocess, sys

FACTOR = 10.0      # how far a measured agreement may drift before it is flagged
GOLDEN = 1e-13     # elementwise tolerance for --golden

# --golden compares BKT's output against a stored copy of itself, which is a
# sharper test than agreement with BerkeleyGW once the work becomes pure
# optimisation. The body agrees with BerkeleyGW only at 1.7e-9, so a restructuring
# that perturbed the output by 1e-12 would pass the recorded-agreement check
# unnoticed; against a golden copy it shows immediately. The tolerance is not
# zero because reordering a sum changes the last bits -- the bare-term
# accumulation order changes under the loop reorder, tiling changes it again, and
# the MPI reduction order changes with the rank count.

# case -> (input file, produced file, checker, checker args, expected relative agreements)
CASES = {
    "wse2.kx": dict(
        dir="bgw/wfn", inp="bkt.x.regress.inp", out="kx.bkt.h5",
        check="kx_vs_bgw.py", args=["kx.bkt.h5", "../kernel/bsemat.h5"],
        expect={"elementwise": 1.0e-15, "eigenvalues": 3.9e-16},
        note="spinor exchange, nspinor=2, same wavefunction file as BerkeleyGW"),
    "wse2.kd": dict(
        dir="bgw/wfn", inp="bkt.direct.regress.inp", out="kd.bkt.h5",
        check="kd_vs_bgw.py", args=["kd.bkt.h5", "../kernel/bsemat.h5", "../kernel/epsmat.h5"],
        expect={"head": 5.1e-15, "wing": 8.5e-10, "body": 1.7e-09},
        note="spinor direct, untruncated. head is the sensitive one -- it is the "
             "region that exposed the nine-digit-q bias twice"),
    "wse2.total": dict(
        dir="bgw/wfn", inp=None, out=None,
        check="kd_kx_vs_kernelh5.py", args=["kd.bkt.h5", "kx.bkt.h5", "../kernel/kernel.h5"],
        expect={"q != 0": 1.4e-09},
        note="Kd - Kx against the assembled kernel.h5"),
    "wse2.spectrum": dict(
        dir="bgw/wfn", inp=None, out=None,
        check="bse_spectrum_vs_bgw.py",
        args=["bkt.direct.regress.inp", "kx.bkt.h5", "kd.bkt.h5",
              "../absorption/eigenvalues.dat"],
        expect={"spectrum": 1.21e-06, "lowest": 2.47e-08},
        note="the whole chain, wavefunctions -> excitons, against an explicit "
             "absorption.x run. These are 1e-6, not 1e-15, and the ceiling is "
             "BerkeleyGW's: absorption.x rebuilds the q->0 head from an "
             "interpolated eps^-1(0,0) table (epsdiag.dat, nine-digit q). "
             "Assembling H from BerkeleyGW's OWN bsemat.h5 reproduces the same "
             "1.6e-6 eV, so BKT does not introduce it. Do NOT tighten these "
             "without redoing that argument -- see PROGRESS 2026-09-10."),
    "wse2.kexx": dict(
        dir="bgw/wfn", inp="bkt.kexx.regress.inp", out="kexx.bkt.h5",
        check="kexx_selfcheck.py", args=["kexx.bkt.h5"],
        expect={"hermiticity": 5.3e-15, "pairconj": 1.5e-16},
        note="calculation = \"exchange_kernel\", which had NO coverage at all and is "
             "the only remaining consumer of the nbnd input. There is no BerkeleyGW "
             "counterpart, so the checks are the tensor's own symmetries, measured "
             "rather than assumed; the golden copy is what pins the numbers. Bands "
             "1..4 are a fixture, not physics."),
    "sc221.kx.trunc": dict(
        dir="folding221/bse", inp="bkt.xtrunc.inp", out="kx.trunc.h5",
        check="kx_vs_bgw.py", args=["kx.trunc.h5", "../kernel_sc-trunc/bsemat.h5"],
        expect={"elementwise": 1.7e-15, "eigenvalues": 7.9e-16},
        note="slab-truncated exchange, nv=2 nc=4 (unequal, which the axis mapping "
             "would not catch if they were equal)"),
    "sc221.kd.trunc": dict(
        dir="folding221/bse", inp="bkt.trunc.inp", out="kd.trunc.h5",
        check="kd_vs_bgw.py", args=["kd.trunc.h5", "../kernel_sc-trunc/bsemat.h5",
                                    "../sc/4-eps-trunc/epsmat.h5"],
        expect={"head": 1.0e-15, "wing": 1.7e-10, "body": 2.1e-10},
        note="slab truncation end to end, against a kernel.x run also truncated"),
    "sc221.kd.untrunc": dict(
        dir="folding221/bse", inp="bkt.direct.inp", out="kd.direct.h5",
        check="kd_vs_bgw.py", args=["kd.direct.h5", "../kernel_sc/bsemat.h5",
                                    "../sc/4-eps/epsmat.h5"],
        expect={"head": 1.1e-15, "wing": 7.0e-11, "body": 2.1e-10},
        note="the untruncated control for the case above"),
    # --- the 32x32 physical case ------------------------------------------
    # root="scratch" because these outputs are ~1 GiB each and CFS has a quota;
    # they live in the repo's (gitignored) scratch tree, not in BKT_REFDATA.
    # They exist to give phase 2 a golden copy of the paths that only this case
    # exercises: slab truncation, the q=0 mini-BZ average, the pair grid at
    # 1024 k, the head anchor on q outside the Wigner-Seitz cell, and finite Q.
    "wse2_32.kx": dict(
        root="scratch", dir="wse2_32/7-bkt", inp="bkt.x.inp", out="kx.Q0.h5",
        heavy=True, check="kx_vs_bgw.py",
        args=["kx.Q0.h5", "../5-kernel/bsemat.h5"],
        expect={"elementwise": 2.67e-15, "eigenvalues": 4.91e-16},
        note="BSE exchange at Q=0, physical settings. Exact against BerkeleyGW, "
             "so this one is a true agreement check as well as a golden anchor."),
    "wse2_32.kd": dict(
        root="scratch", dir="wse2_32/7-bkt", inp="bkt.direct.inp", out="kd.head0.h5",
        heavy=True, check="kd_vs_bgw.py",
        args=["kd.head0.h5", "../5-kernel/bsemat.h5", "../4-eps/epsmat.h5"],
        expect={"head": 2.83e-03, "wing": 6.21e-03, "body": 2.78e-03},
        note="BSE direct at Q=0, physical settings. These expect values are the "
             "FROZEN RESIDUAL direct.regions.finegrid -- they are NOT machine "
             "precision and are not supposed to be. The golden copy is the real "
             "gate here; see FROZEN_RESIDUALS before touching them."),
    "wse2_32.kx.Q": dict(
        root="scratch", dir="wse2_32/7-bkt", inp="bkt.x.Q.inp", out="kx.Q5.h5",
        heavy=True, check="kx_vs_bgw.py",
        args=["kx.Q5.h5", "../5-kernel-Q/bsemat.h5"],
        expect={"elementwise": 1.68e-04},
        note="BSE exchange at Q = b1/32. Frozen residual exchange.finiteQ."),
    "wse2_32.kd.Q": dict(
        root="scratch", dir="wse2_32/7-bkt", inp="bkt.direct.Q.inp", out="kd.headQ.h5",
        heavy=True, check="kd_vs_bgw.py",
        args=["kd.headQ.h5", "../5-kernel-Q/bsemat.h5", "../4-eps/epsmat.h5"],
        expect={"head": 2.92e-03, "wing": 6.35e-03, "body": 2.80e-03},
        note="BSE direct at Q = b1/32. Same frozen residual as wse2_32.kd -- the "
             "numbers are within 4% of the Q=0 ones, which is the evidence that "
             "it is not a finite-Q effect."),
    "wse2_32.spectrum": dict(
        root="scratch", dir="wse2_32/7-bkt", inp=None, out=None, heavy=True,
        check="bse_spectrum_vs_bgw.py",
        args=["bkt.direct.inp", "kx.bkt.h5", "kd.bkt.h5",
              "../6-absorption/eigenvalues.dat", "1e-3"],
        expect={"spectrum": 2.26e-04, "lowest": 2.26e-04},
        note="THE physical-settings case: 32x32x1, 1024 k, slab truncation AND the "
             "q=0 mini-BZ average, against a full BerkeleyGW chain that cost ~10 h. "
             "Agreement is 0.69 meV and PERFECTLY RIGID (std 0.0000 meV over 4096 "
             "states) because it is entirely the q=0 head: 0.230% of that term, "
             "which is 0.74 sigma of BerkeleyGW's Monte Carlo noise for the same "
             "average. BKT's quadrature is the more accurate side. Do NOT tighten "
             "this -- the ceiling is BerkeleyGW's sampling, not BKT. Marked heavy: "
             "regenerating kx/kd needs 64 ranks and ~6 min, so --run skips it "
             "unless --heavy or --only names it."),
    "sqrt7.kd.folded": dict(
        dir="folding/bse", inp="bkt.folded.inp", out="kd.folded.h5",
        check="kd_vs_bgw.py", args=["kd.folded.h5", "../kernel_sc/bsemat.h5",
                                    "../sc/4-eps/epsmat.h5"],
        expect={"head": 4.1e-05, "wing": 1.2e-04, "body": 9.2e-05},
        note="NON-DIAGONAL M (det 7) with folded unit-cell screening. These are 1e-4, "
             "not 1e-15, and that is correct: the two DFT calculations are not "
             "identical (non-commensurate FFT grids, band-set mismatch). Verified "
             "as inherited, not introduced, by the linearity test -- see PROGRESS "
             "2026-09-10. Do NOT tighten these without redoing that argument."),
}

# ---------------------------------------------------------------------------
# Residuals that the golden copies FREEZE IN.
#
# Phase 2 is optimisation: the gate becomes "did the output change", not "does it
# agree with BerkeleyGW". That is the right gate, but it means the golden files
# encode current behaviour INCLUDING the disagreements below, which are real and
# unexplained. Blessing them was a deliberate act, not an oversight.
#
# When one of these is diagnosed and fixed, the fix will change the golden files
# and the suite will report CHANGED on cases that are in fact now more correct.
# The procedure is then: confirm the change is confined to what the fix should
# touch, re-bless, log why in PROGRESS.md, AND edit this registry plus the
# `expect` values of the affected cases. Do not silently --bless.
# ---------------------------------------------------------------------------
FROZEN_RESIDUALS = {
    "direct.regions.finegrid": dict(
        value=2.8e-3, cases=["wse2_32.kd", "wse2_32.kd.Q"],
        note="Kd_head/wing/body vs BerkeleyGW's mats/* at 32x32. Present "
             "IDENTICALLY at Q=0 and finite Q, so not a finite-Q effect. Confined "
             "to q outside the Wigner-Seitz cell. The head anchor of formalism 6.5 "
             "improved rms 7.3x and the near-boundary shell 500x but did not close "
             "it; the residual survives on q where both codes now pick the same "
             "head. INVISIBLE IN THE TOTAL Kd and therefore in the spectrum, which "
             "is why it does not block phase 2. Leading untested hypothesis: "
             "BerkeleyGW's k-list uses a different representative for 178 of 1024 "
             "points, so the bare complement (bare_box - bare_sph), a ball cut on "
             "|G|^2 about whichever representative each code holds, is a "
             "differently centred ball -- a large-|q|-only effect, which is where "
             "the residual lives. WHEN FIXED: Kd_head/wing/body change, Kd total "
             "should NOT (check that first -- if the total moves, the fix is "
             "wrong); re-bless kd goldens, update the expect values here."),
    "exchange.finiteQ": dict(
        value=1.7e-4, cases=["wse2_32.kx.Q"],
        note="Kx vs BerkeleyGW at Q = b1/32. Genuinely introduced by finite Q "
             "(Q=0 is exact at 2.7e-15). Ruled out: umklapp (residual flat across "
             "umklapp classes, worst where nothing folds), the head (93% of the "
             "kernel norm but only 6.4% of the difference), and the cutoff "
             "convention (a binary differing only in that line gives the same "
             "number). Worth 7.4 ueV in the spectrum. UNTESTED at larger Q -- "
             "everything so far is one grid step. WHEN FIXED: Kx at finite Q "
             "changes and Q=0 must NOT; re-bless kx.Q golden, update expect."),
    "direct.wing.body.3x3": dict(
        value=1.7e-9, cases=["wse2.kd"],
        note="the ~1e-9 in the direct wing and body at q != 0 on the 3x3 "
             "reference, unchanged through every restructuring since it appeared "
             "and still not isolated. Small enough that it has never mattered; "
             "recorded so that a future improvement is recognised as one rather "
             "than flagged as drift."),
}

# quantities that are NOT checked against BerkeleyGW, recorded as values
SCALARS = {
    "q0.avg.W": dict(value=1475.595, tol=1e-3, units="Ha.Bohr^3",
        note="<W> over the hexagonal mini-BZ, WS2 2x2x1 truncated, 3x3 k-grid. "
             "BerkeleyGW's extract_vcoul.x gives 1468.708, a 0.47% deviation which "
             "is 1.5 sigma of ITS Monte Carlo noise (measured 0.31% at 2.5e6 "
             "samples). Agreement here is capped by BerkeleyGW, not by BKT."),
}

PAT = re.compile(r"(PASS|FAIL)\s+(\S+)\s+.*?rel\s+([0-9.eE+-]+)")
PAT2 = re.compile(r"(PASS|FAIL)\s+(elementwise|eigenvalues|Frobenius\s+ratio).*?"
                  r"(?:rel\s+|\|1-r\|\s+)([0-9.eE+-]+)")
PAT3 = re.compile(r"(PASS|FAIL)\s+(q\s*!=\s*0).*?rel\s+([0-9.eE+-]+)")


def parse(out):
    got = {}
    for pat in (PAT2, PAT3, PAT):
        for m in pat.finditer(out):
            key = re.sub(r"\s+", " ", m.group(2)).strip()
            got.setdefault(key, float(m.group(3)))
    return got


def h5_maxdiff(a, b):
    """Largest elementwise relative difference between two BKT output files."""
    import h5py, numpy as np
    worst = 0.0
    with h5py.File(a) as fa, h5py.File(b) as fb:
        keys = [k for k in fa.keys() if k in fb]
        if not keys:
            return float("inf")
        for k in keys:
            x, y = np.asarray(fa[k]), np.asarray(fb[k])
            if x.shape != y.shape:
                return float("inf")
            scale = max(np.abs(y).max(), 1e-300)
            worst = max(worst, float(np.abs(x - y).max()) / scale)
    return worst


# ---------------------------------------------------------------------------
# Invariants: properties that must hold whatever the implementation.
#
# These need no stored reference at all, which is what makes them the right
# first line for an optimisation phase: they survive re-blessing, they cannot
# drift, and they catch the specific things that a rewrite breaks -- reductions,
# races, indexing, uninitialised memory -- rather than the things a physics
# comparison catches.
#
# Two are deliberately weaker than they look and say so at the point of use.
# ---------------------------------------------------------------------------

def _cx(path, name):
    import h5py, numpy as np
    with h5py.File(path) as f:
        a = f[name][...]
    return a[..., 0] + 1j * a[..., 1]


def inv_hermiticity(path):
    """K^x = A^dag V A is Hermitian by construction. A broken reduction, a race
    on a shared accumulator, or a transposed index shows up here immediately."""
    import numpy as np
    K = _cx(path, "Kx")
    nk, nv, nc = K.shape[0], K.shape[2], K.shape[3]
    n = nk * nv * nc
    M = np.transpose(K, (0, 2, 3, 1, 4, 5)).reshape(n, n)
    return float(np.abs(M - M.conj().T).max() / max(np.abs(M).max(), 1e-300))


def inv_partition(path):
    """Kd is written as Fh+Fw+Fb, so this must be exactly zero -- not `small`.
    Any nonzero value means the three buffers and the total disagree, i.e. the
    gather or the tile placement is wrong for at least one block."""
    import numpy as np
    K = _cx(path, "Kd")
    S = _cx(path, "Kd_head") + _cx(path, "Kd_wing") + _cx(path, "Kd_body")
    return float(np.abs(K - S).max() / max(np.abs(K).max(), 1e-300))


def inv_pairconj(path):
    """Kexx(12,34) = conj(Kexx(21,43)): the tensor's own symmetry, with no
    reference and no BerkeleyGW counterpart."""
    import numpy as np
    K = _cx(path, "Kexx")
    return float(np.abs(K - np.conj(np.transpose(K, (0, 1, 3, 2, 5, 4)))).max()
                 / max(np.abs(K).max(), 1e-300))


FILE_INVARIANTS = {
    "hermiticity": dict(fn=inv_hermiticity, needs="kx.bkt.h5", tol=1e-14,
        note="K^x Hermitian"),
    "partition":   dict(fn=inv_partition,   needs="kd.bkt.h5", tol=0.0,
        note="Kd == head+wing+body, EXACTLY (it is written as their sum)"),
    "pairconj":    dict(fn=inv_pairconj,    needs="kexx.bkt.h5", tol=1e-14,
        note="Kexx pair-conjugation symmetry"),
}


def _sub_ranks(srun, n):
    """Rewrite the -n in a launcher string, so one --srun serves every count."""
    return re.sub(r"(-n\s*)\d+", lambda m: m.group(1) + str(n), srun)


def run_invariants(a, root, bkt, ex):
    """T1-T7. Returns a list of failures."""
    import shutil, tempfile
    bad = []
    wd = os.path.join(root, "bgw", "wfn")
    if not os.path.isdir(wd):
        print("  invariants: SKIP (no bgw/wfn)"); return bad

    def report(name, val, tol, note):
        ok = val <= tol
        print(f"  {name:22s} {'ok  ' if ok else 'FAIL'} {val:9.2e}  (limit {tol:.0e})  {note}")
        if not ok: bad.append(f"invariant:{name}")

    # --- file-level: no re-run needed -------------------------------------
    for name, c in FILE_INVARIANTS.items():
        p = os.path.join(wd, c["needs"])
        if not os.path.exists(p):
            print(f"  {name:22s} SKIP  (no {c['needs']}; run --run first)"); continue
        report(name, c["fn"](p), c["tol"], c["note"])

    if not a.srun:
        print("  (rerun invariants need --srun; skipping ranks/threads/repeat/recip)")
        return bad

    inp, out = "bkt.x.regress.inp", "kx.bkt.h5"
    base = os.path.join(wd, "_inv_base.h5")
    # The invariants re-run the same input that produces the case list's output,
    # so they would otherwise consume it and leave the golden check with nothing
    # to compare. Stash it and put it back.
    keep = os.path.join(wd, out)
    stash = os.path.join(wd, "_inv_stash.h5") if os.path.exists(keep) else None
    if stash: shutil.copy(keep, stash)

    def run(tag, ranks=None, threads=None, extra_inp=None):
        env = dict(os.environ)
        if threads: env["OMP_NUM_THREADS"] = str(threads)
        srun = _sub_ranks(a.srun, ranks) if ranks else a.srun
        src = extra_inp or inp
        prod = os.path.join(wd, out)
        if os.path.exists(prod): os.remove(prod)        # never trust a stale file
        shutil.rmtree(os.path.join(wd, "kx.parts"), ignore_errors=True)
        r = subprocess.run(srun.split() + [bkt, src], cwd=wd,
                           capture_output=True, text=True, env=env)
        if r.returncode != 0 or not os.path.exists(prod):
            print(f"  {tag:22s} FAIL  bkt.x exited {r.returncode}")
            bad.append(f"run:{tag}")
            return None
        dst = os.path.join(wd, f"_inv_{tag}.h5")
        shutil.move(prod, dst)
        return dst

    # T1 rank-count invariance. The pair grid changes shape, so the MPI
    # reduction order changes; anything above the noise floor is a real bug.
    r1 = run("ranks_a", ranks=a.ranks[0])
    r2 = run("ranks_b", ranks=a.ranks[1])
    if r1 and r2:
        report("ranks", h5_maxdiff(r1, r2), a.tol,
               f"P={a.ranks[0]} vs P={a.ranks[1]}")
        shutil.copy(r1, base)

    # T2 thread-count invariance.
    r3 = run("threads", ranks=a.ranks[0], threads=1)
    if r3 and os.path.exists(base):
        report("threads", h5_maxdiff(r3, base), a.tol, "OMP_NUM_THREADS=1 vs default")

    # T3 run-to-run determinism. Bitwise, deliberately: the moment this fails,
    # a reduction has become order-dependent (atomics), and that is a decision
    # to take knowingly rather than discover later as irreproducibility.
    r4 = run("repeat", ranks=a.ranks[0])
    if r4 and os.path.exists(base):
        report("repeat", h5_maxdiff(r4, base), a.bitwise_tol, "same run twice, bitwise")

    # T7 reciprocal-vector invariance. Q = -b1 maps every k to itself, so the
    # answer must equal Q=0 while the whole finite-Q path runs.
    #
    # NOTE this is a test of the EXCHANGE only. For the direct term it is
    # structurally blind: at Q = -b1 every k folds with the same U, so
    # G0c = G0 - (U1-U2) = G0 and idx is the identity, and the finite-Q branch
    # reduces bitwise to the Q=0 branch. Its 1e-16 there proves nothing. See
    # formalism 11.4. Do not extend this case to bse_direct and call it covered.
    # (Written for the pre-2026-09-14 valence-shift convention; the argument
    # survives the conduction-shift switch unchanged -- same-U folds still
    # collapse the differenced umklapp.)
    if os.path.exists(base):
        src = open(os.path.join(wd, inp)).read()
        src = re.sub(r"^\s*exciton_Q\s*=.*$", "", src, flags=re.M)
        src = src.replace("calculation", "exciton_Q = -1.0 0.0 0.0\ncalculation", 1)
        gp = os.path.join(wd, "_inv_recip.inp")
        open(gp, "w").write(src)
        r5 = run("recip", ranks=a.ranks[0], extra_inp="_inv_recip.inp")
        if r5:
            report("recip", h5_maxdiff(r5, base), a.tol,
                   "Q=-b1 vs Q=0 (EXCHANGE ONLY -- blind for bse_direct)")

    # T12 (v,c) tiling of the exchange. Resident form factors (every k-point
    # built once, no transform in the pair loop) against the tiled pair loop
    # (a store of k1's form factors, k2's passing through in tiles, rebuilt
    # as needed). The same transform of the same product gives the same form
    # factor and every kernel element is its own sum, so the tiling decides
    # WHICH transforms run and never a value. Also at finite Q. Measured 0.0
    # when introduced (2026-09-27).
    if os.path.exists(base):
        for store, tile in ((0, 1), (3, 2)):
            src = open(os.path.join(wd, inp)).read()
            src = src.replace("calculation", f"vc_store = {store}\nvc_tile = {tile}\ncalculation", 1)
            open(os.path.join(wd, "_inv_vct.inp"), "w").write(src)
            rt = run(f"vctile_{store}_{tile}", ranks=a.ranks[0], extra_inp="_inv_vct.inp")
            if rt:
                report(f"vc tile {tile}, store {store}", h5_maxdiff(rt, base), a.bitwise_tol,
                       "exchange, tiled vs resident form factors, bitwise")
        src = open(os.path.join(wd, inp)).read()
        src = re.sub(r"^\s*exciton_Q\s*=.*$", "", src, flags=re.M)
        srcq = src.replace("calculation", "exciton_Q = 0.333333333333333 0.0 0.0\ncalculation", 1)
        open(os.path.join(wd, "_inv_q.inp"), "w").write(srcq)
        open(os.path.join(wd, "_inv_qt.inp"), "w").write(
            srcq.replace("calculation", "vc_store = 3\nvc_tile = 2\ncalculation", 1))
        rq  = run("finiteq", ranks=a.ranks[0], extra_inp="_inv_q.inp")
        rqt = run("finiteq_tiled", ranks=a.ranks[0], extra_inp="_inv_qt.inp")
        if rq and rqt:
            report("vc tile at finite Q", h5_maxdiff(rqt, rq), a.bitwise_tol,
                   "exchange at Q = b1/3, tiled vs resident, bitwise")

        # T13 restart of the exchange, as T11 for the direct kernel.
        src = open(os.path.join(wd, inp)).read()
        open(os.path.join(wd, "_inv_xstop.inp"), "w").write(
            src.replace("calculation", "max_pairs = 3\ncalculation", 1))
        shutil.rmtree(os.path.join(wd, "kx.parts"), ignore_errors=True)
        prod = os.path.join(wd, out)
        if os.path.exists(prod): os.remove(prod)
        srun = _sub_ranks(a.srun, a.ranks[0])
        r = subprocess.run(srun.split() + [bkt, "_inv_xstop.inp"], cwd=wd, capture_output=True, text=True)
        pd = os.path.join(wd, "kx.parts")
        nparts = len([f for f in os.listdir(pd) if f.endswith(".h5")]) if os.path.isdir(pd) else 0
        if r.returncode != 0 or os.path.exists(prod) or nparts == 0:
            print(f"  {'restart (exchange)':22s} FAIL  the stopped run exited {r.returncode}, "
                  f"kernel written: {os.path.exists(prod)}, part files: {nparts}")
            bad.append("restart_x:stop")
        else:
            r = subprocess.run(srun.split() + [bkt, inp], cwd=wd, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(prod):
                print(f"  {'restart (exchange)':22s} FAIL  the continuing run exited {r.returncode}")
                bad.append("restart_x:continue")
            else:
                report("restart (exchange)", h5_maxdiff(prod, base), a.bitwise_tol,
                       "stopped after 3 pairs per rank, continued, bitwise")
                os.remove(prod)
        shutil.rmtree(pd, ignore_errors=True)

    # T8 tile-sweep invariance (bse_direct). The (c,c') tile size decides how
    # many conduction form factors are materialised at once and NOTHING else:
    # every kernel element's contraction is self-contained, so any tile size
    # must reproduce the one-tile result bitwise. Measured 0.0 when introduced
    # (2026-09-13, formalism 9.8); this is the license for the planner to pick
    # the tile from the memory budget. Uses the direct input, so it also covers
    # the compacted-M path T1-T3 do not touch.
    inp_d, out_d = "bkt.direct.regress.inp", "kd.bkt.h5"
    keep_d = os.path.join(wd, out_d)
    stash_d = os.path.join(wd, "_inv_stash_kd.h5") if os.path.exists(keep_d) else None
    if stash_d: shutil.copy(keep_d, stash_d)

    def run_kd(tag, extra_inp=None, fresh=True):
        src = extra_inp or inp_d
        prod = os.path.join(wd, out_d)
        if os.path.exists(prod): os.remove(prod)        # never trust a stale file
        if fresh: shutil.rmtree(os.path.join(wd, "kd.parts"), ignore_errors=True)
        r = subprocess.run(a.srun.split() + [bkt, src], cwd=wd,
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(prod):
            print(f"  {tag:22s} FAIL  bkt.x exited {r.returncode}")
            bad.append(f"run:{tag}")
            return None
        dst = os.path.join(wd, f"_inv_{tag}.h5")
        shutil.move(prod, dst)
        return dst

    d0 = run_kd("tile_all")
    if d0:
        for tile in (1, 3):
            src = open(os.path.join(wd, inp_d)).read()
            src = src.replace("calculation", f"cc_tile = {tile}\ncalculation", 1)
            gp = os.path.join(wd, f"_inv_tile{tile}.inp")
            open(gp, "w").write(src)
            dt = run_kd(f"tile_{tile}", extra_inp=f"_inv_tile{tile}.inp")
            if dt:
                report(f"tile {tile} vs all", h5_maxdiff(dt, d0), a.bitwise_tol,
                       f"cc_tile={tile} vs one tile, bitwise")

        # T9 u-cache-capacity invariance. The same u(G) through the same plan
        # gives the same field bitwise on every rebuild, so the capacity picks
        # WHICH transforms happen and never a value. capacity 2 is the legal
        # minimum and thrashes on every access -- the harshest setting.
        # Measured 0.0 when introduced (2026-09-14, formalism 9.8); the
        # license for allocation-driven cache sizing.
        for uc in (2, 5):
            src = open(os.path.join(wd, inp_d)).read()
            src = src.replace("calculation", f"u_cache = {uc}\ncalculation", 1)
            gp = os.path.join(wd, f"_inv_ucache{uc}.inp")
            open(gp, "w").write(src)
            du = run_kd(f"ucache_{uc}", extra_inp=f"_inv_ucache{uc}.inp")
            if du:
                report(f"ucache {uc} vs unbounded", h5_maxdiff(du, d0), a.bitwise_tol,
                       f"u_cache={uc} vs unbounded, bitwise")

        # T10 k-cache-capacity invariance. The u(G) pool holds k_cache
        # k-points and reads the others from their files when a pair needs
        # them; the same file gives the same coefficients, so the capacity
        # picks WHICH reads happen and never a value. 2 is the smallest pool
        # that holds a pair. Measured 0.0 when introduced (2026-09-26).
        for kc in (2,):
            src = open(os.path.join(wd, inp_d)).read()
            src = src.replace("calculation", f"k_cache = {kc}\ncalculation", 1)
            gp = os.path.join(wd, f"_inv_kcache{kc}.inp")
            open(gp, "w").write(src)
            dk = run_kd(f"kcache_{kc}", extra_inp=f"_inv_kcache{kc}.inp")
            if dk:
                report(f"kcache {kc} vs unbounded", h5_maxdiff(dk, d0), a.bitwise_tol,
                       f"k_cache={kc} vs unbounded, bitwise")

        # T11 restart invariance. A run stopped after max_pairs pairs per rank
        # leaves them in kd.parts and writes no kernel; the run that continues
        # reads them back and computes the rest. A pair's block does not
        # depend on which run computed it, so the kernel is the uninterrupted
        # one. Measured 0.0 when introduced (2026-09-27).
        src = open(os.path.join(wd, inp_d)).read()
        src = src.replace("calculation", "max_pairs = 3\ncalculation", 1)
        open(os.path.join(wd, "_inv_stop.inp"), "w").write(src)
        shutil.rmtree(os.path.join(wd, "kd.parts"), ignore_errors=True)
        prod = os.path.join(wd, out_d)
        if os.path.exists(prod): os.remove(prod)
        r = subprocess.run(a.srun.split() + [bkt, "_inv_stop.inp"], cwd=wd,
                           capture_output=True, text=True)
        nparts = len([f for f in os.listdir(os.path.join(wd, "kd.parts")) if f.endswith(".h5")]) \
                 if os.path.isdir(os.path.join(wd, "kd.parts")) else 0
        if r.returncode != 0 or os.path.exists(prod) or nparts == 0:
            print(f"  {'restart':22s} FAIL  the stopped run exited {r.returncode}, "
                  f"kernel written: {os.path.exists(prod)}, part files: {nparts}")
            bad.append("restart:stop")
        else:
            # What a kill in the middle of a write leaves behind: a temporary
            # file cut short, and (it should not happen, the rename comes
            # after the close) a file with the final name that is not HDF5.
            # Both must be ignored, not read.
            pd = os.path.join(wd, "kd.parts")
            whole = sorted(f for f in os.listdir(pd) if f.endswith(".h5"))[0]
            cut = open(os.path.join(pd, whole), "rb").read()[:2000]
            open(os.path.join(pd, "part.0.r99998.00000.h5.tmp"), "wb").write(cut)
            open(os.path.join(pd, "part.0.r99999.00000.h5"), "wb").write(cut)
            dr = run_kd("restart", fresh=False)
            if dr:
                report("restart vs one run", h5_maxdiff(dr, d0), a.bitwise_tol,
                       "stopped after 3 pairs per rank, continued past two damaged files, bitwise")
                left = sorted(os.listdir(pd)) if os.path.isdir(pd) else []
                if left != ["part.0.r99998.00000.h5.tmp", "part.0.r99999.00000.h5"]:
                    print(f"  {'restart':22s} FAIL  kd.parts holds {left} after the kernel was written")
                    bad.append("restart:cleanup")
            shutil.rmtree(pd, ignore_errors=True)
    if stash_d: shutil.move(stash_d, keep_d)

    if stash: shutil.move(stash, keep)
    for f in os.listdir(wd):
        if f.startswith("_inv_"): os.remove(os.path.join(wd, f))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("BKT_REFDATA"),
                    help="reference data tree (or set BKT_REFDATA)")
    ap.add_argument("--bkt", default="build/bkt.x")
    ap.add_argument("--run", action="store_true", help="rerun BKT before checking")
    ap.add_argument("--srun", default="", help='launcher, e.g. "srun -n 9 -c 2"')
    ap.add_argument("--only", default=None, help="run one case by name")
    ap.add_argument("--golden", action="store_true",
                    help="also compare each output elementwise against golden/")
    ap.add_argument("--bless", action="store_true",
                    help="overwrite golden/ with the current outputs (say why in PROGRESS.md)")
    ap.add_argument("--heavy", action="store_true",
                    help="also run cases marked heavy (large, slow, many ranks)")
    ap.add_argument("--invariants", action="store_true",
                    help="run the implementation-independent checks (T1-T7) instead "
                         "of the case list; needs --srun for the rerun ones")
    ap.add_argument("--bitwise-tol", type=float, default=1e-12,
                    help="tolerance for the invariants that compare two schedules of the same sums "
                         "(repeat, tile, cache, restart). A strict-IEEE CPU build gives exactly 0 "
                         "(pass 0 to demand it); an -Ofast build or a device binary reorders sums "
                         "at the 1e-16 level")
    ap.add_argument("--ranks", default="4,9",
                    help="two rank counts for the invariance check, e.g. 4,9")
    ap.add_argument("--tol", type=float, default=1e-12,
                    help="tolerance for the rerun invariants. 1e-12 is ~10x the "
                         "reassociation floor: the bare_box sum runs over nfft "
                         "terms, so random-walk error is sqrt(nfft)*eps ~ 1e-13. "
                         "Measure it with --invariants rather than trusting this.")
    a = ap.parse_args()
    if not a.data:
        sys.exit("need --data or BKT_REFDATA (see tests/README.md)")
    root = os.path.abspath(a.data)
    here = os.path.dirname(os.path.abspath(__file__))
    ex   = here                                 # the checker scripts sit beside this file
    bkt  = os.path.abspath(a.bkt)
    scratch = os.path.abspath(os.path.join(here, "..", "scratch"))
    a.ranks = [int(x) for x in a.ranks.split(",")]

    if a.invariants:
        bad = run_invariants(a, root, bkt, ex)
        print()
        print("  all invariants held" if not bad else f"  FAILED: {', '.join(bad)}")
        return 1 if bad else 0

    bad = []
    for name, c in CASES.items():
        if a.only and a.only != name:
            continue
        if c.get("heavy") and not (a.heavy or a.only == name):
            continue
        croot = scratch if c.get("root") == "scratch" else root
        wd = os.path.join(croot, c["dir"])
        if not os.path.isdir(wd):
            print(f"  {name:20s} SKIP  (no {c['dir']})"); continue
        if a.run and c["inp"]:
            shutil.rmtree(os.path.join(wd, "kd.parts"), ignore_errors=True)   # never resume a test run
            shutil.rmtree(os.path.join(wd, "kx.parts"), ignore_errors=True)
            cmd = (a.srun.split() if a.srun else []) + [bkt, c["inp"]]
            r = subprocess.run(cmd, cwd=wd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  {name:20s} FAIL  bkt.x exited {r.returncode}")
                bad.append(name); continue
            prod = {"kx_vs_bgw.py": "kx.bkt.h5",
                    "kexx_selfcheck.py": "kexx.bkt.h5"}.get(c["check"], "kd.bkt.h5")
            if c["out"] != prod and os.path.exists(os.path.join(wd, prod)):
                os.replace(os.path.join(wd, prod), os.path.join(wd, c["out"]))
        if (a.golden or a.bless) and c["out"]:
            gp = os.path.join(croot, "golden", c["dir"].replace("/", "_") + "_" + c["out"])
            cur = os.path.join(wd, c["out"])
            if a.bless:
                os.makedirs(os.path.dirname(gp), exist_ok=True)
                subprocess.run(["cp", cur, gp], check=True)
                print(f"  {name:20s} blessed {os.path.basename(gp)}")
            elif not os.path.exists(cur):
                print(f"  {name:20s} FAIL  no output {c['out']}; run --run first")
                bad.append(name)
            elif not os.path.exists(gp):
                print(f"  {name:20s} FAIL  no golden copy; run --bless first"); bad.append(name)
            else:
                d = h5_maxdiff(cur, gp)
                ok = d <= GOLDEN
                print(f"  {name:20s} {'ok  ' if ok else 'CHANGED'} golden       "
                      f"{d:9.2e}  (limit {GOLDEN:.0e})")
                if not ok:
                    bad.append(f"{name}:golden")
        r = subprocess.run([sys.executable, os.path.join(ex, c["check"])] + c["args"],
                           cwd=wd, capture_output=True, text=True)
        got = parse(r.stdout)
        for key, want in c["expect"].items():
            hit = next((v for k, v in got.items() if k.startswith(key)), None)
            if hit is None:
                print(f"  {name:20s} FAIL  '{key}' not reported"); bad.append(name); continue
            drift = hit / want if want else float("inf")
            ok = (1.0 / FACTOR) <= drift <= FACTOR
            print(f"  {name:20s} {'ok  ' if ok else 'DRIFT'} {key:12s} "
                  f"{hit:9.2e}  (recorded {want:.1e}, x{drift:.2g})")
            if not ok:
                bad.append(f"{name}:{key}")
    print()
    if bad:
        print(f"  {len(bad)} drifted: {', '.join(sorted(set(bad)))}")
        print("  A value that moved is not automatically a bug -- but it needs an")
        print("  explanation recorded in PROGRESS.md before the number here is updated.")
        return 1
    print("  all recorded agreements held")
    return 0


if __name__ == "__main__":
    sys.exit(main())
