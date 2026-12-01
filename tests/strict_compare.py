#!/usr/bin/env python3
"""Cross-binary comparison: run every regression case with two bkt.x binaries
and report the max |difference| of their outputs.

The intended use is two strict-IEEE builds (cmake -DBKT_FAST_MATH=OFF) of two
source trees, where a semantics-preserving change must give 0.0 bitwise. It is
also the CPU-side of the GPU gate (a device build against a strict CPU build
at the reserved 1e-12).

    python3 tests/strict_compare.py --a path/to/bkt.x --b path/to/bkt.x \
        --srun "srun -n 9 -c 2" [--only case] [--heavy]

Cases and their working directories come from tests/regression.py (CASES,
$BKT_REFDATA). Each case is run with A then B in its own directory, the
outputs are copied aside, and the case directory is left as B produced it.
"""
import argparse, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regression as R


def run_case(bkt, srun, wd, inp):
    shutil.rmtree(os.path.join(wd, "kd.parts"), ignore_errors=True)   # never resume a test run
    shutil.rmtree(os.path.join(wd, "kx.parts"), ignore_errors=True)
    cmd = (srun.split() if srun else []) + [bkt, inp]
    r = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first bkt.x")
    ap.add_argument("--b", required=True, help="second bkt.x")
    ap.add_argument("--srun", default="", help='launcher, e.g. "srun -n 9 -c 2"')
    ap.add_argument("--only", default=None)
    ap.add_argument("--heavy", action="store_true")
    ap.add_argument("--keep", default="strict_cmp", help="directory for the stashed outputs")
    ap.add_argument("--tol", type=float, default=0.0, help="max |diff| accepted (0 = bitwise)")
    a = ap.parse_args()
    root = os.environ.get("BKT_REFDATA", "")
    if not root:
        sys.exit("set BKT_REFDATA")
    os.makedirs(a.keep, exist_ok=True)
    bad = []
    for name, c in R.CASES.items():
        if not c.get("inp"):
            continue
        if a.only and a.only != name:
            continue
        if c.get("heavy") and not (a.heavy or a.only == name):
            continue
        if c.get("root") == "scratch":
            continue
        wd = os.path.join(root, c["dir"])
        if not os.path.isdir(wd):
            print(f"  {name:20s} SKIP  (no {c['dir']})"); continue
        prod = {"kx_vs_bgw.py": "kx.bkt.h5",
                "kexx_selfcheck.py": "kexx.bkt.h5"}.get(c["check"], "kd.bkt.h5")
        outs = {}
        for tag, bkt in (("A", os.path.abspath(a.a)), ("B", os.path.abspath(a.b))):
            p = os.path.join(wd, prod)
            if os.path.exists(p): os.remove(p)
            rc = run_case(bkt, a.srun, wd, c["inp"])
            if rc != 0 or not os.path.exists(p):
                print(f"  {name:20s} FAIL  {tag} exited {rc}"); bad.append(name); break
            dst = os.path.join(a.keep, f"{name}_{tag}.h5")
            shutil.copy(p, dst); outs[tag] = dst
        if len(outs) < 2:
            continue
        # leave the directory as B produced it, under the case's expected name
        if c["out"] != prod and os.path.exists(os.path.join(wd, prod)):
            os.replace(os.path.join(wd, prod), os.path.join(wd, c["out"]))
        d = R.h5_maxdiff(outs["A"], outs["B"])
        print(f"  {name:20s} {'ok  ' if d <= a.tol else 'DIFF'}  A vs B  {d:9.2e}  (tol {a.tol:.0e})")
        if d > a.tol: bad.append(name)
    print()
    print(("  bitwise identical" if a.tol == 0.0 else f"  all within {a.tol:.0e}") if not bad
          else f"  {len(bad)} differ: {', '.join(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
