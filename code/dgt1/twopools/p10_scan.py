# Problem 10: structured scan in b and delta at fixed (D, a, C): number of test rates at which the
# two-pool profile is not deterred under iterated D1, and where those rates lie.
# Usage: python -I p10_scan.py D a C
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss, test_rate, rate_grid

D, a, C = (float(x) for x in sys.argv[1:4])
print("D=%.3f a=%.3f C=%.3f  D(D-2)=%.3f  4D(D-1)=%.3f" % (D, a, C, D * (D - 2), 4 * D * (D - 1)))
for delta in (1e-6, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1):
    for b in np.linspace(-0.9, 0.9, 19):
        p = profile(D, a, C, b, delta)
        z = np.unique(np.concatenate([np.linspace(-1, 1, 241), [b]]))
        U = eq_loss(p, z)
        # on-path check: no type prefers the other pool (boundary indifference makes this automatic)
        rows = []
        for r in rate_grid(p, 120):
            ok, margin, rounds, hull = test_rate(p, r, z, U)
            if not ok:
                rows.append((r, margin, rounds))
        gap = p["rB"] - p["rA"]
        if rows:
            pos = [(x[0] - p["rA"]) / gap for x in rows]
            print("delta=%.0e b=%+.2f wA=%+.3f rA=%+.3f rB=%+.3f fails %3d  pos in gap units [%.4f, %.4f]  max margin %.3g  rounds<=%d"
                  % (delta, b, p["wA"], p["rA"], p["rB"], len(rows), min(pos), max(pos), max(x[1] for x in rows), max(x[2] for x in rows)))
        else:
            print("delta=%.0e b=%+.2f wA=%+.3f rA=%+.3f rB=%+.3f fails   0  SURVIVES the coarse test" % (delta, b, p["wA"], p["rA"], p["rB"]))
