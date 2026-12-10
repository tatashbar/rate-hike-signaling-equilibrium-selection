# Problem 10: dense re-test of one two-pool profile at many off-path rates, with emphasis on rates next to
# the two pool rates. Reports every family of rates and the number at which the rate is not deterred.
# Usage: python -I p10_survivor_check.py D a C b delta [NTYPES]
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import p10_twopool as e

D, a, C, b, delta = (float(x) for x in sys.argv[1:6])
N = int(sys.argv[6]) if len(sys.argv) > 6 else 1201
p = e.profile(D, a, C, b, delta)
z = np.unique(np.concatenate([np.linspace(-1, 1, N), [b], b + np.array([-1e-2, -1e-3, -1e-4, -1e-5, 1e-5, 1e-4, 1e-3, 1e-2])]))
z = z[(z >= -1) & (z <= 1)]
U = e.eq_loss(p, z)
rA, rB = p["rA"], p["rB"]; gap = rB - rA
print("D=%.4f a=%.4f C=%.4f b=%+.5f delta=%.3e  a/(D(D-2))=%.3f  wA=%.8f rA=%.8f rB=%.8f types=%d" % (D, a, C, b, delta, a / (D * (D - 2)), p["wA"], rA, rB, z.size))
fam = [
    ("rB - delta*[1e-8..1], 500 log-spaced", rB - delta * np.logspace(-8, 0, 500)),
    ("rB - delta*[1..1e4], 300 log-spaced", rB - delta * np.logspace(0, 4, 300)),
    ("rA + delta*[1e-8..1], 500 log-spaced", rA + delta * np.logspace(-8, 0, 500)),
    ("rA + delta*[1..1e4], 300 log-spaced", rA + delta * np.logspace(0, 4, 300)),
    ("interior of the gap, 4000 equally spaced", rA + gap * np.linspace(0, 1, 4002)[1:-1]),
    ("above rB by [1e-12..30], 600 log-spaced", rB + np.logspace(-12, np.log10(30), 600)),
    ("below rA by [1e-12..30], 600 log-spaced", rA - np.logspace(-12, np.log10(30), 600)),
]
total_bad = 0
for name, rates in fam:
    rates = rates[(rates != rA) & (rates != rB)]
    if "interior" in name or "delta" in name:
        rates = rates[(rates > rA) & (rates < rB)]
    res = [(r,) + e.test_rate(p, r, z, U) for r in rates]
    bad = [x for x in res if not x[1]]
    total_bad += len(bad)
    worst = max(x[2] for x in res)
    extra = ""
    if bad:
        extra = " ; first at r = %.10f ((r-rA)/gap = %.6f), margin there %.3g, hull [%.4f, %.4f]" % (bad[0][0], (bad[0][0] - rA) / gap, bad[0][2], bad[0][4][0], bad[0][4][1])
    print("  %-42s: %4d rates, not deterred at %4d ; largest margin %.4g (deterred iff <= 0)%s" % (name, len(res), len(bad), worst, extra))
for flag, tol in ((False, 1e-11), (True, 1e-9), (True, 1e-13)):
    e.TOL = tol
    rates = np.concatenate([rB - delta * np.logspace(-6, 0, 120), rA + delta * np.logspace(-6, 0, 120), rA + gap * np.linspace(0, 1, 802)[1:-1],
                            rB + np.logspace(-9, 1.3, 150), rA - np.logspace(-9, 1.3, 150)])
    rates = rates[(rates != rA) & (rates != rB)]
    nb = sum(1 for r in rates if not e.test_rate(p, r, z, U, dom_over_all=flag)[0])
    print("  variant: deleting type over %s, tolerance %.0e: %d rates, not deterred at %d" % ("I" if flag else "types in play", tol, rates.size, nb))
print("TOTAL not deterred (main run): %d" % total_bad)
