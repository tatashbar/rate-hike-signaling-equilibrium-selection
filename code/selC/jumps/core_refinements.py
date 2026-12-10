"""For the backfiring-core candidate: does it survive D2 and iterated D1 at the gap rates?"""
import sys, numpy as np
from backfire_core import build_core
from d1lib import Lfun, d2_survivors, iterated_d1, deterring_beliefs
B, C, a, z1, z2 = [float(x) for x in sys.argv[1:6]]; lo, hi = -1.0, 1.0
z, w, info = build_core(B, C, a, lo, hi, z1, z2, 801)
m = z.copy(); r = w + C * z; U = Lfun(B, C, a, r, m, z)
ra2, rb2 = info['wa2'] + C * z2, info['wb2'] + C * z2
for rr in np.linspace(ra2, rb2, 9)[1:-1]:
    s2, _ = d2_survivors(B, C, a, rr, z, U, lo, hi)
    f2 = deterring_beliefs(B, C, a, rr, z, U, z[s2].min(), z[s2].max(), lo, hi) if len(s2) else 'all-deleted'
    si, (ml, mh) = iterated_d1(B, C, a, rr, z, U, lo, hi)
    fi = deterring_beliefs(B, C, a, rr, z, U, z[si].min(), z[si].max(), lo, hi) if len(si) else 'all-deleted'
    print(f"r={rr:.4f}  D2 survivors {np.round(z[s2],3)[:6]} deter {fi if False else f2}   iterD1 survivors {np.round(z[si],3)[:6]} deter {fi}")
