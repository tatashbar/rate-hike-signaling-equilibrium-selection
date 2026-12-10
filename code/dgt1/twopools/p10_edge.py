# Problem 10: rates very close to the two pool rates. For the two-pool profile (D, a, C, b, delta) test
# rB - eps, rB + eps, rA + eps, rA - eps for eps from 1e-13 to 1e-1 (relative to the gap rB - rA), and a dense
# interior grid. Reports, for each family, the range of eps at which the rate is NOT deterred.
# Usage: python -I p10_edge.py D a C b delta [N]
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss, test_rate

D, a, C, b, delta = (float(x) for x in sys.argv[1:6])
N = int(sys.argv[6]) if len(sys.argv) > 6 else 961
p = profile(D, a, C, b, delta)
z = np.unique(np.concatenate([np.linspace(-1, 1, N), [b], b + np.array([-1e-3, -1e-4, -1e-5, 1e-5, 1e-4, 1e-3])]))
z = z[(z >= -1) & (z <= 1)]
U = eq_loss(p, z)
gap = p["rB"] - p["rA"]
print("D=%g a=%g C=%g b=%g delta=%g : wA=%.9f wB=%.9f rA=%.9f rB=%.9f types=%d" % (D, a, C, b, delta, p["wA"], p["wB"], p["rA"], p["rB"], z.size))
eps = np.logspace(-13, -1, 97)
for name, rates in (("rB - eps*gap", p["rB"] - eps * gap), ("rB + eps*gap", p["rB"] + eps * gap),
                    ("rA + eps*gap", p["rA"] + eps * gap), ("rA - eps*gap", p["rA"] - eps * gap)):
    bad = []
    for e, r in zip(eps, rates):
        ok, margin, rounds, hull = test_rate(p, r, z, U)
        if not ok:
            bad.append((e, margin, rounds, hull))
    if bad:
        print("  %s: not deterred at %d of %d rates; eps from %.3g to %.3g; margins from %.3g to %.3g; example hull [%.4f, %.4f] after %d rounds"
              % (name, len(bad), eps.size, bad[0][0], bad[-1][0], min(x[1] for x in bad), max(x[1] for x in bad), bad[0][3][0], bad[0][3][1], bad[0][2]))
    else:
        print("  %s: deterred at all %d rates" % (name, eps.size))
inner = p["rA"] + gap * np.linspace(0, 1, 2003)[1:-1]
outer = np.concatenate([p["rB"] + np.linspace(0.1 * gap, 6 * gap, 1200), p["rA"] - np.linspace(0.1 * gap, 6 * gap, 1200)])
for name, rates in (("interior of the gap, 2001 rates", inner), ("beyond the pools, 2400 rates", outer)):
    bad = [(r, test_rate(p, r, z, U)[1]) for r in rates if not test_rate(p, r, z, U)[0]]
    print("  %s: not deterred at %d ; %s" % (name, len(bad), ("positions (r-rA)/gap from %.5f to %.5f, largest margin %.3g" % ((bad[0][0] - p["rA"]) / gap if name[0] == "i" else min((x[0] - p["rA"]) / gap for x in bad), (bad[-1][0] - p["rA"]) / gap if name[0] == "i" else max((x[0] - p["rA"]) / gap for x in bad), max(x[1] for x in bad))) if bad else ""))
