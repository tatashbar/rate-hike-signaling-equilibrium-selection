# Problem 10: search for two-pool profiles that survive iterated D1, testing first the rates next to the
# pool rates (inside the delta-windows), then rates outside. Uniform prior on [-1, 1], linear game, D > 1, C > 0.
# Usage: python -I p10_search2.py MODE NDRAWS SEED NPROC
#   MODE: boxb (note's box, |b| < 0.05), box (note's box, any b), above (a > D(D-2)), below (a < D(D-2))
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss, test_rate
from p10_window import rates_outside

FW = np.array([1e-3, 1e-2, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999])

def run_profile(p):
    z = np.unique(np.concatenate([np.linspace(-1, 1, 241), [p["b"]]]))
    U = eq_loss(p, z)
    d = p["delta"]
    wr = np.concatenate([p["rB"] - FW * d, p["rA"] + FW * d])
    wr = wr[(wr > p["rA"]) & (wr < p["rB"])]
    for r in wr:
        if not test_rate(p, r, z, U)[0]:
            return "window"
    for r in rates_outside(p, 160):
        if not test_rate(p, r, z, U)[0]:
            return "outside"
    z = np.unique(np.concatenate([np.linspace(-1, 1, 601), [p["b"]]]))
    U = eq_loss(p, z)
    for r in np.concatenate([wr, p["rB"] - d * np.linspace(0.001, 0.999, 200), p["rA"] + d * np.linspace(0.001, 0.999, 200)]):
        if p["rA"] < r < p["rB"] and not test_rate(p, r, z, U)[0]:
            return "window-dense"
    for r in rates_outside(p, 900):
        if not test_rate(p, r, z, U)[0]:
            return "outside-dense"
    return "SURVIVES"

def draw(rng, mode):
    while True:
        if mode in ("box", "boxb"):
            D = rng.uniform(5.2, 6.0); a = rng.uniform(7.0, 11.6); C = rng.uniform(1.8, 2.0)
            delta = 10 ** rng.uniform(-6, np.log10(6e-3))
            b = rng.uniform(-0.05, 0.05) if mode == "boxb" else rng.uniform(-0.95, 0.95)
        else:
            D = 1 + 10 ** rng.uniform(-2, np.log10(6.0)); a = 10 ** rng.uniform(-1.3, 1.8)
            C = 10 ** rng.uniform(-2, 0.6); delta = 10 ** rng.uniform(-6, 0.5)
            b = rng.uniform(-0.95, 0.95)
            if mode.endswith("b"):            # near-equal pools with the boundary near the middle
                b = rng.uniform(-0.05, 0.05); delta = 10 ** rng.uniform(-6, -2)
                C = 10 ** rng.uniform(-1, 0.6)
            thr = D * (D - 2)
            if mode.startswith("above") and not a > thr: continue
            if mode.startswith("below") and not a < thr: continue
        p = profile(D, a, C, b, delta)
        if p is not None:
            return p

def worker(args):
    mode, n, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = draw(rng, mode)
        out.append((p, run_profile(p)))
    return out

if __name__ == "__main__":
    from multiprocessing import Pool
    mode = sys.argv[1]; n = int(sys.argv[2]); seed = int(sys.argv[3]); nproc = int(sys.argv[4])
    t0 = time.time()
    with Pool(nproc) as pool:
        chunks = pool.map(worker, [(mode, n // nproc, seed + i) for i in range(nproc)])
    allr = [x for c in chunks for x in c]
    print("mode=%s draws=%d seed=%d time=%.0fs" % (mode, len(allr), seed, time.time() - t0))
    for key in ("window", "outside", "window-dense", "outside-dense", "SURVIVES"):
        print("  first failure %-14s: %d" % (key, sum(1 for p, r in allr if r == key)))
    for reg, cond in (("a > D(D-2)", lambda p: p["a"] > p["D"] * (p["D"] - 2)), ("a < D(D-2)", lambda p: p["a"] < p["D"] * (p["D"] - 2))):
        print("  regime %s: %d draws, %d survive" % (reg, sum(1 for p, r in allr if cond(p)), sum(1 for p, r in allr if cond(p) and r == "SURVIVES")))
    for p, r in [x for x in allr if x[1] in ("SURVIVES", "outside-dense", "window-dense")][:40]:
        print("  %s D=%.4f a=%.4f C=%.4f b=%+.5f delta=%.3e a/(D(D-2))=%.3f" % (r, p["D"], p["a"], p["C"], p["b"], p["delta"], p["a"] / (p["D"] * (p["D"] - 2))))
