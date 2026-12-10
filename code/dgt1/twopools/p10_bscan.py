# Problem 10: for fixed (D, a, C), which boundaries b and gaps delta pass at every rate outside the two
# delta-windows, and what happens inside the windows.
# Usage: python -I p10_bscan.py D a C
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss, test_rate
from p10_window import rates_outside, FR

D, a, C = (float(x) for x in sys.argv[1:4])
print("D=%g a=%g C=%g  D(D-2)=%.3f" % (D, a, C, D * (D - 2)))
for delta in (1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 6e-3, 2e-2):
    for b in (0.0, 0.001, 0.003, 0.01, 0.02, 0.04, 0.07, -0.003, -0.02, -0.07):
        p = profile(D, a, C, b, delta)
        z = np.unique(np.concatenate([np.linspace(-1, 1, 601), [b]]))
        U = eq_loss(p, z)
        rs = rates_outside(p, 900)
        bad = [r for r in rs if not test_rate(p, r, z, U)[0]]
        wB = sum(1 for f in FR if not test_rate(p, p["rB"] - f * delta, z, U)[0])
        wA = sum(1 for f in FR if not test_rate(p, p["rA"] + f * delta, z, U)[0])
        gap = p["rB"] - p["rA"]
        where = "" if not bad else " at (r-rA)/gap in [%.5f, %.5f], (r-rB)/delta of the nearest %.3g" % (
            (min(bad) - p["rA"]) / gap, (max(bad) - p["rA"]) / gap, min(abs(np.array(bad) - p["rB"])) / delta)
        print("delta=%.0e b=%+.3f : outside the windows not deterred at %4d of %d rates%s ; window B %d/7, window A %d/7"
              % (delta, b, len(bad), rs.size, where, wB, wA))
