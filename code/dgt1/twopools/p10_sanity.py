# Problem 10 sanity checks of the iterated-D1 engine against statements of the supplement:
#  (1) Proposition S17: for a <= D(D-2), pooling of all types at r = 0 satisfies D1 when C = 0.
#  (2) the same pool for a > D(D-2) should fail (the paper's regimes), and with C > 0 we just report.
#  (3) Proposition S19: a two-pool profile with wB - wA > C(hi - lo) fails at rates in the stated window.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import test_rate, profile, eq_loss

def single_pool(D, a, C, N=401, R=400, span=None):
    p = dict(D=D, a=a, C=C, B=C + D)
    z = np.linspace(-1, 1, N)
    U = (0.0) ** 2 + a * z ** 2          # pool at r = 0, belief 0: P = 0, eps = z
    span = span or 3 * (1 + C + D)
    rates = np.concatenate([np.logspace(-6, np.log10(span), R), -np.logspace(-6, np.log10(span), R)])
    bad = []
    for r in rates:
        ok, margin, rounds, hull = test_rate(p, r, z, U)
        if not ok:
            bad.append((r, margin, rounds, hull))
    return bad, rates.size

for (D, a, C) in [(3.0, 2.0, 0.0), (3.0, 2.9, 0.0), (5.5, 9.0, 0.0), (2.5, 1.0, 0.0), (3.0, 3.5, 0.0), (3.0, 10.0, 0.0), (1.5, 1.0, 0.0),
                  (3.0, 2.0, 0.5), (5.5, 9.0, 1.9), (5.5, 9.0, 0.1), (5.5, 9.0, 0.01)]:
    bad, n = single_pool(D, a, C)
    msg = "none" if not bad else "first at r=%.4g (margin %.3g, rounds %d, hull [%.3f, %.3f]); range of failing r [%.4g, %.4g]" % (
        bad[0][0], bad[0][1], bad[0][2], bad[0][3][0], bad[0][3][1], min(b[0] for b in bad), max(b[0] for b in bad))
    print("full pool at 0: D=%.2f a=%.2f C=%.2f  a/(D(D-2))=%.3f  failing rates %d/%d  %s" % (D, a, C, a / (D * (D - 2)) if D != 2 else float("inf"), len(bad), n, msg))

# (3) Proposition S19 window
for (D, a, C, b, delta) in [(1.5, 1.0, 0.05, 0.1, 0.5), (3.0, 2.0, 0.02, -0.2, 0.3), (5.5, 9.0, 0.001, 0.3, 0.1)]:
    p = profile(D, a, C, b, delta)
    z = np.unique(np.concatenate([np.linspace(-1, 1, 401), [b]]))
    U = eq_loss(p, z)
    Ub = float(eq_loss(p, np.array([b]))[0])
    # roots of L(r, b, b) = U(b): (B b - r)^2 + a (b + C b - r)^2 = Ub
    A2 = 1 + a; A1 = -2 * (p["B"] * b + a * (1 + C) * b); A0 = (p["B"] * b) ** 2 + a * ((1 + C) * b) ** 2 - Ub
    disc = A1 * A1 - 4 * A2 * A0
    rm, rp = (-A1 - np.sqrt(disc)) / (2 * A2), (-A1 + np.sqrt(disc)) / (2 * A2)
    lo_w, hi_w = max(rm, p["wA"] + C * 1.0), min(rp, p["wB"] + C * (-1.0))
    if hi_w > lo_w:
        rs = np.linspace(lo_w, hi_w, 43)[1:-1]
        res = [test_rate(p, r, z, U)[0] for r in rs]
        print("S19 window: D=%.2f a=%.2f C=%.3f b=%.2f delta=%.2f  window (%.4f, %.4f): deterred at %d of %d window rates (the proposition says 0)" % (D, a, C, b, delta, lo_w, hi_w, sum(res), len(res)))
    else:
        print("S19 window empty for", D, a, C, b, delta)
