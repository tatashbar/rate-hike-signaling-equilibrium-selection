"""High-resolution verification of a backfiring-core candidate (see backfire_core.py).
usage: python3 core_verify.py B C a z1 z2 n_types n_rates_per_gap"""
import sys, numpy as np
from backfire_core import build_core
from d1lib import check_profile, Lfun, d1_survivors, deterring_beliefs
B, C, a, z1, z2 = [float(x) for x in sys.argv[1:6]]
n = int(sys.argv[6]); ng = int(sys.argv[7]); lo, hi = -1.0, 1.0; D = B - C
z, w, info = build_core(B, C, a, lo, hi, z1, z2, n)
m = z.copy(); r = w + C * z
assert np.all(np.diff(w) >= -1e-13) and np.all(np.diff(r) >= -1e-13)
ra2, rb2 = info['wa2'] + C * z2, info['wb2'] + C * z2
rb1, ra1 = info['wb1'] + C * z1, info['wa1'] + C * z1
print(f"B={B} C={C} a={a} D={D:.4f} u-={info['um']:.5f} u+={info['up']:.5f} c-={C+info['um']:.5f} (<B: backfires on core)")
print(f"on-path rates: [{r[0]:.5f},{rb1:.5f}] U [{ra1:.5f},{ra2:.5f}] U [{rb2:.5f},{r[-1]:.5f}]")
print(f"w(hi)-FI_w(hi)={w[-1]-info['FIw']*hi:.4e}  FI_w(lo)-w(lo)={info['FIw']*lo-w[0]:.4e}")
# continuum global-IC check: max over types of U(z) - min over a dense set of on-path pairs
zz = np.linspace(lo, hi, 4 * n + 1)
zd, wd, _ = build_core(B, C, a, lo, hi, z1, z2, 4 * n + 1)
rd = wd + C * zd
U = Lfun(B, C, a, r, m, z)
Lmin = np.full(n, np.inf)
for k in range(0, len(zd), 2000):
    Lmin = np.minimum(Lmin, Lfun(B, C, a, rd[None, k:k+2000], zd[None, k:k+2000], z[:, None]).min(axis=1))
print(f"IC: max_z U(z)-min_pairs L = {(U-Lmin).max():.3e}")
rates = np.r_[np.linspace(ra2, rb2, ng + 2)[1:-1], np.linspace(rb1, ra1, ng + 2)[1:-1],
              np.linspace(r[0] - 10, r[0], 200, endpoint=False), np.linspace(r[-1], r[-1] + 10, 201)[1:],
              np.linspace(r[0] - 0.05, r[0], 50, endpoint=False), np.linspace(r[-1], r[-1] + 0.05, 51)[1:]]
res = check_profile(B, C, a, z, r, m, lo, hi, rates)
print(f"PBE failures {len(res['pbe_fail'])}, D1 failures {len(res['d1_fail'])} out of {len(rates)} off-path rates")
# minimal margin: at each gap rate, report survivors and the deterring set
worst = None
for rr in np.r_[np.linspace(ra2, rb2, 12)[1:-1]]:
    s, ne = d1_survivors(B, C, a, rr, z, U, lo, hi)
    fr = deterring_beliefs(B, C, a, rr, z, U, z[s].min(), z[s].max(), lo, hi)
    print(f"  r={rr:.4f}: survivors {np.round(z[s],4)[:8]}{'...' if len(s)>8 else ''}; deterring means {[(round(x,4),round(y,4)) for x,y in fr][:2]}")
