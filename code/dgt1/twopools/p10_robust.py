# Problem 10: robustness of the window finding to (i) the reading of the definition (the deleting type z'
# ranges over all of I, or only over the types still in play), (ii) the comparison tolerance, (iii) the
# type grid. Rates r = rB - f*delta.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import p10_twopool as e

cases = [(5.6, 9.0, 1.9, 0.0, 1e-3), (5.6, 9.0, 1.9, 0.0, 1e-5), (5.3, 11.0, 1.85, 0.0, 3e-3), (5.9, 7.5, 1.98, 0.0, 1e-4),
         (5.6, 9.0, 1.9, 0.002, 1e-3)]
for (D, a, C, b, delta) in cases:
    p = e.profile(D, a, C, b, delta)
    print("D=%g a=%g C=%g b=%g delta=%g" % (D, a, C, b, delta))
    for N in (241, 1201):
        z = np.unique(np.concatenate([np.linspace(-1, 1, N), [b]]))
        U = e.eq_loss(p, z)
        for tol in (1e-9, 1e-11, 1e-13):
            e.TOL = tol
            for flag in (True, False):
                res = []
                for f in (0.1, 0.5, 0.9, 1.1, 1.5, 3.0, -0.5):
                    ok, margin, rounds, hull = e.test_rate(p, p["rB"] - f * delta, z, U, dom_over_all=flag)
                    res.append("%s(%.2g)" % ("D" if ok else "N", margin))
                print("   types %4d tol %.0e z' over %s : f=0.1,0.5,0.9,1.1,1.5,3,-0.5 -> %s" % (N, tol, "I    " if flag else "Theta", " ".join(res)))
print("D = deterred, N = not deterred; in brackets the smallest over admissible beliefs of the largest gain")
