# Problem 10: brute-force replay of iterated D1 at one off-path rate, independent of the closed-form
# gain intervals: gains g_z(m) = U(z) - L(r, m, z) are evaluated on a grid of beliefs m in [-1, 1].
# Round k: M_k = [min, max] of the types still in play; delete z if {m in M_k: g_z >= 0} is empty or is
# contained in {m: g_z' > 0} for one z' != z (z' over all types). Stop if a round would delete every type.
# Deterred iff some m in the final M has g_z(m) <= 0 for all z.
# Usage: python -I p10_brute.py D a C b delta frac    (rate r = rB - frac*delta)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from p10_twopool import profile, eq_loss

D, a, C, b, delta, frac = (float(x) for x in sys.argv[1:7])
p = profile(D, a, C, b, delta)
r = p["rB"] - frac * delta
NZ, NM = 401, 20001
z = np.linspace(-1, 1, NZ)
m = np.linspace(-1, 1, NM)
U = eq_loss(p, z)
B = C + D
g = U[:, None] - ((B * m[None, :] - r) ** 2 + a * (z[:, None] + C * m[None, :] - r) ** 2)   # NZ x NM
print("D=%g a=%g C=%g b=%g delta=%g ; rate r = rB - %g*delta = %.9f (rA=%.6f rB=%.6f)" % (D, a, C, b, delta, frac, r, p["rA"], p["rB"]))
alive = np.ones(NZ, bool)
Mlo, Mhi = -1.0, 1.0
tol = 1e-12
for rnd in range(1, 50):
    inM = (m >= Mlo - 1e-15) & (m <= Mhi + 1e-15)
    W = (g >= -tol) & inM[None, :]
    S = (g > tol)
    dele = np.zeros(NZ, bool); why = {}
    for i in np.where(alive)[0]:
        if not W[i].any():
            dele[i] = True; why[i] = "no weak gain"
            continue
        cover = S[:, W[i]].all(axis=1)
        cover[i] = False
        if cover.any():
            dele[i] = True; why[i] = "dominated by z'=%.3f" % z[np.where(cover)[0][0]]
    if dele[alive].all():
        print("round %d would delete every type: stop" % rnd); break
    if not dele.any():
        print("round %d deletes nothing: stop" % rnd); break
    k = np.where(dele)[0]
    alive &= ~dele
    print("round %d: M = [%.4f, %.4f]; deletes %d types, z from %.4f to %.4f (%d by empty gain set); survivors z in [%.4f, %.4f] (%d types)"
          % (rnd, Mlo, Mhi, k.size, z[k].min(), z[k].max(), sum(1 for i in k if why[i] == "no weak gain"), z[alive].min(), z[alive].max(), alive.sum()))
    ex = [i for i in k if why[i] != "no weak gain"]
    if ex:
        print("    examples: z=%.3f %s ; z=%.3f %s" % (z[ex[0]], why[ex[0]], z[ex[-1]], why[ex[-1]]))
    Mlo, Mhi = z[alive].min(), z[alive].max()
inM = (m >= Mlo) & (m <= Mhi)
worst = g[:, inM].max(axis=0)
j = worst.argmin()
print("final M = [%.4f, %.4f]; min over m in M of the largest gain = %.6g at m = %.4f (deterred iff <= 0); the type that gains most there: z = %.3f"
      % (Mlo, Mhi, worst[j], m[inM][j], z[g[:, inM][:, j].argmax()]))
allw = g.max(axis=0)
print("for comparison, over all m in [-1, 1]: min of the largest gain = %.6g at m = %.4f" % (allw.min(), m[allw.argmin()]))
