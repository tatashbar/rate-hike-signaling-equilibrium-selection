# Problem 10 diagnostic: for draws in the note's box, how many test rates break the profile and where.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss, test_rate, rate_grid, draw

def diag(p, N=241, R=120, dom_over_all=True):
    z = np.unique(np.concatenate([np.linspace(-1, 1, N), [p["b"]]]))
    U = eq_loss(p, z)
    rows = []
    for r in rate_grid(p, R):
        ok, margin, rounds, hull = test_rate(p, r, z, U, dom_over_all)
        rows.append((r, ok, margin, rounds, hull[0], hull[1]))
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else "box"
    rng = np.random.default_rng(seed)
    best = []
    for i in range(n):
        p = draw(rng, mode)
        for flag in (True, False):
            rows = diag(p, dom_over_all=flag)
            bad = [x for x in rows if not x[1]]
            lo_, hi_ = min(p["rA"], p["rB"]), max(p["rA"], p["rB"])
            pos = [(x[0] - lo_) / (hi_ - lo_) for x in bad]
            print("D=%.3f a=%.3f C=%.3f b=%+.3f delta=%.2e | dom_all=%s fails %3d/%d ; position of failing rates in units of the gap: min %.4f max %.4f ; worst margin %.3e"
                  % (p["D"], p["a"], p["C"], p["b"], p["delta"], flag, len(bad), len(rows),
                     min(pos) if pos else np.nan, max(pos) if pos else np.nan, max(x[2] for x in rows)))
