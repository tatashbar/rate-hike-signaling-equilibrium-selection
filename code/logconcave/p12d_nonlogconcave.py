# Problem 12(d): without log-concave components, the step "Y increasing => G' >= 0" (Lemma L, Corollary 5)
# fails. Components e, nu i.i.d. with a symmetric bounded density that is a mixture of four narrow bumps
# at -1, -1/3, 1/3, 1 (weights w1 at +-1, wc at +-1/3, w1 > 2 wc) plus a small uniform floor so that the
# density is positive on the whole support. F is smooth and increasing.
# Run: python -I p12d_nonlogconcave.py > p12d_nonlogconcave.out
import numpy as np

def density(x, w1, wc, h, floor):
    bump = lambda c: np.maximum(1 - np.abs(x - c) / h, 0.0) / h        # triangular bump, mass 1
    core = w1 * (bump(-1.0) + bump(1.0)) + wc * (bump(-1 / 3) + bump(1 / 3))
    L = 1.0 + h
    uni = (np.abs(x) <= L) / (2 * L)
    return (1 - floor) * core / (2 * w1 + 2 * wc) + floor * uni

def cond_mean(F, m, w1, wc, h, floor, n=200001):
    L = 1.0 + h
    e = np.linspace(-L, L, n)
    wgt = density(e, w1, wc, h, floor) * density(m - e, w1, wc, h, floor)
    return np.trapezoid(F(e) * wgt, e) / np.trapezoid(wgt, e), np.trapezoid(e * wgt, e) / np.trapezoid(wgt, e)

F = lambda e: 1 / (1 + np.exp(-(e - 2 / 3) * 12))       # smooth, strictly increasing
for (w1, wc, h, floor) in ((1.0, 0.2, 0.05, 0.0), (1.0, 0.2, 0.05, 0.02), (1.0, 0.4, 0.05, 0.02), (1.0, 0.6, 0.05, 0.02)):
    print("w1=%.1f wc=%.1f bump half-width=%.2f floor=%.2f  (discrete prediction: P(e~1|m=0)=%.4f, P(e~1|m=2/3)=%.4f)"
          % (w1, wc, h, floor, w1 ** 2 / (2 * w1 ** 2 + 2 * wc ** 2), w1 / (2 * w1 + wc)))
    for m in (0.0, 0.2, 0.4, 0.5, 0.6, 2 / 3, 0.8, 1.0):
        try:
            cF, ce = cond_mean(F, m, w1, wc, h, floor)
            print("   m=%.4f: E[F(e)|m]=%.5f   E[e|m]=%.5f (= m/2 = %.5f)" % (m, cF, ce, m / 2))
        except Exception as ex:
            print("   m=%.4f: not in the support" % m)
