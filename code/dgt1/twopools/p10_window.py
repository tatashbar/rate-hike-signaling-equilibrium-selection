# Problem 10: two-pool profiles, iterated D1, with the two windows of width delta next to the pool rates
# tested separately:  window B = (rB - delta, rB),  window A = (rA, rA + delta).
# For each drawn profile:
#   outside = passes at every test rate outside the two windows (the kind of survivor the note reports)
#   full    = passes also at the window rates
# Usage: python -I p10_window.py MODE NDRAWS SEED     MODE = boxb (note's box, b near 0), box, above, below
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss, test_rate

FR = np.array([0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])

def rates_outside(p, R):
    rA, rB, d = p["rA"], p["rB"], p["delta"]
    gap = rB - rA
    parts = []
    if gap > 2.2 * d:
        parts.append(np.linspace(rA + 1.05 * d, rB - 1.05 * d, R))
        parts.append(rA + d * np.array([1.05, 1.2, 1.5, 2, 3, 5, 10, 30, 100]))
        parts.append(rB - d * np.array([1.05, 1.2, 1.5, 2, 3, 5, 10, 30, 100]))
    span = 3.0 * (1 + p["C"] + p["D"])
    parts.append(rB + np.logspace(-9, np.log10(span), R // 2))
    parts.append(rA - np.logspace(-9, np.log10(span), R // 2))
    r = np.concatenate(parts)
    inside = ((r > rA) & (r <= rA + d)) | ((r >= rB - d) & (r < rB))
    return r[~inside]

def run_profile(p, N=241, R=160):
    z = np.unique(np.concatenate([np.linspace(-1, 1, N), [p["b"]]]))
    U = eq_loss(p, z)
    for r in rates_outside(p, R):
        if not test_rate(p, r, z, U)[0]:
            return dict(outside=False)
    # dense confirmation outside
    z = np.unique(np.concatenate([np.linspace(-1, 1, 601), [p["b"]]]))
    U = eq_loss(p, z)
    for r in rates_outside(p, 900):
        if not test_rate(p, r, z, U)[0]:
            return dict(outside=False, coarse_only=True)
    wB = [test_rate(p, p["rB"] - f * p["delta"], z, U) for f in FR]
    wA = [test_rate(p, p["rA"] + f * p["delta"], z, U) for f in FR]
    return dict(outside=True, winB_fail=sum(1 for x in wB if not x[0]), winA_fail=sum(1 for x in wA if not x[0]),
                winB_margin=max(x[1] for x in wB), winA_margin=max(x[1] for x in wA))

def draw(rng, mode):
    while True:
        if mode in ("box", "boxb"):
            D = rng.uniform(5.2, 6.0); a = rng.uniform(7.0, 11.6); C = rng.uniform(1.8, 2.0)
            delta = 10 ** rng.uniform(-6, np.log10(6e-3))
            b = rng.uniform(-0.25, 0.25) if mode == "boxb" else rng.uniform(-0.95, 0.95)
        else:
            D = 1 + 10 ** rng.uniform(-2, np.log10(6.0)); a = 10 ** rng.uniform(-1.3, 1.8)
            C = 10 ** rng.uniform(-2, 0.6); delta = 10 ** rng.uniform(-6, 0.5)
            b = rng.uniform(-0.95, 0.95)
            thr = D * (D - 2)
            if mode == "above" and not a > thr: continue
            if mode == "below" and not a < thr: continue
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
    mode = sys.argv[1]; n = int(sys.argv[2]); seed = int(sys.argv[3])
    t0 = time.time()
    with Pool(4) as pool:
        chunks = pool.map(worker, [(mode, n // 4, seed + i) for i in range(4)])
    allr = [x for c in chunks for x in c]
    outs = [(p, r) for p, r in allr if r["outside"]]
    full = [(p, r) for p, r in outs if r["winB_fail"] == 0 and r["winA_fail"] == 0]
    print("mode=%s draws=%d seed=%d time=%.0fs" % (mode, len(allr), seed, time.time() - t0))
    print("  pass at every rate outside the two delta-windows (dense test, 601 types, about 1800 rates): %d" % len(outs))
    print("  of these, pass also inside both windows (true survivors): %d" % len(full))
    print("  of these, fail in window B only: %d ; in window A only: %d ; in both: %d" % (
        sum(1 for p, r in outs if r["winB_fail"] > 0 and r["winA_fail"] == 0),
        sum(1 for p, r in outs if r["winB_fail"] == 0 and r["winA_fail"] > 0),
        sum(1 for p, r in outs if r["winB_fail"] > 0 and r["winA_fail"] > 0)))
    for reg, cond in (("a > D(D-2)", lambda p: p["a"] > p["D"] * (p["D"] - 2)), ("a < D(D-2)", lambda p: p["a"] < p["D"] * (p["D"] - 2))):
        print("  regime %s: %d draws, %d pass outside the windows, %d true survivors" % (
            reg, sum(1 for p, r in allr if cond(p)), sum(1 for p, r in outs if cond(p)), sum(1 for p, r in full if cond(p))))
    for p, r in outs[:60]:
        print("  OUTSIDE-SURVIVOR D=%.4f a=%.4f C=%.4f b=%+.5f delta=%.3e a/(D(D-2))=%.3f | window B: %d of 7 rates not deterred (margin %.3g) ; window A: %d of 7 (margin %.3g)"
              % (p["D"], p["a"], p["C"], p["b"], p["delta"], p["a"] / (p["D"] * (p["D"] - 2)), r["winB_fail"], r["winB_margin"], r["winA_fail"], r["winA_margin"]))
    json.dump([dict(p=p, r=r) for p, r in outs], open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p10_window_%s_%d.json" % (mode, seed)), "w"), default=float)
