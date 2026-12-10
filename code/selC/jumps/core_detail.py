import sys, numpy as np
from backfire_core import build_core
from d1lib import d1_survivors, deterring_beliefs, Lfun
B, C, a, z1, z2 = [float(x) for x in sys.argv[1:6]]; lo, hi = -1.0, 1.0
z, w, info = build_core(B, C, a, lo, hi, z1, z2, 1601)
m = z.copy(); r = w + C * z; U = Lfun(B, C, a, r, m, z)
ra, rb = info['wa2'] + C * z2, info['wb2'] + C * z2
print("upper gap", ra, rb)
for rr in np.linspace(ra, rb, 16)[1:-1]:
    s, ne = d1_survivors(B, C, a, rr, z, U, lo, hi)
    zs = z[s]
    free = deterring_beliefs(B, C, a, rr, z, U, zs.min(), zs.max(), lo, hi) if len(s) else None
    neg = zs[zs < 0]
    print(f"r={rr:.4f} n_surv={len(s)} surv<0: {len(neg)} [{neg.min() if len(neg) else np.nan:.3f},{neg.max() if len(neg) else np.nan:.3f}]"
          f" surv>=0: {np.round(zs[zs>=0][:6],4)} deter={[(round(x,3),round(y,3)) for x,y in (free or [])][:3]}")
