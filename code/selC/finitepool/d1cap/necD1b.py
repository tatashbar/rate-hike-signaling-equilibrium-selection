import sys as _s, os as _o; _s.path[:0] = [_o.path.dirname(_o.path.abspath(__file__)), _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..')]  # own folder and code/selC/finitepool
"""Sharper necessary D1 condition in family A (see necD1.py for the survivor hull).  At a gap-2 rate r, the
largest gain at belief m is G(m) = g_{z*}(m), z* the type whose net rate equals v(m) = r - C m (Lemma J1, which
holds with pools).  D1 needs some m in [mlo(r), z2] with G(m) <= 0.  We scan m on a grid (numerical)."""
import numpy as np, mpmath as mp, sys
from necD1 import setup, L, family, zeta
mp.mp.dps = 30
def make(p, s):
    f = family(p, s)
    D, C, a, um, up, u0 = [p[k] for k in ('D', 'C', 'a', 'um', 'up', 'u0')]
    al = ((D + a) - (1 + a) * um) / ((1 + a) * (um - up)); be = ((D + a) - (1 + a) * up) / ((1 + a) * (up - um))
    vb, z2 = f['vb'], f['z2']
    zofv = lambda V: z2 * mp.exp(al * mp.log((V - um) / (vb - um)) + be * mp.log((V - up) / (vb - up)))
    def branch_type(wt):          # z > z2 on the branch with w(z) = wt (> w_b)
        lo, hi = up + mp.mpf(10)**-25, vb
        for _ in range(110):
            V = (lo + hi) / 2
            if V * zofv(V) > wt: lo = V      # V decreasing in z, w = V z increasing in z
            else: hi = V
        V = (lo + hi) / 2; return zofv(V), V * zofv(V)
    def G(r, m):
        v = r - C * m
        if v < up * f['z1']:
            z = v / up; U = ((D - up)**2 + a * (1 - up)**2) * z * z
        elif v <= f['wp']:
            z = f['z1'] if v < f['wp'] else f['z2']; U = L(p, f['rp'], f['y'], z) if v == f['wp'] else ((D - up)**2 + a * (1 - up)**2) * z * z
            if v < f['wp']: return ((D - up)**2 + a * (1 - up)**2) * z * z - L(p, r, m, z)
        if v < f['wp'] or v <= f['wb']:
            if v >= f['wp']:
                z = f['z2']; U = f['U2']
        else:
            z, w = branch_type(v); U = (D * z - w)**2 + a * (z - w)**2
        return U - L(p, r, m, z)
    return f, G
def check(p, s, nr=120, nm=400):
    f, G = make(p, s); worst = None
    for k in range(1, nr):
        r = f['rp'] + (f['rb'] - f['rp']) * mp.mpf(k) / nr
        mlo = min(zeta(p, r), f['z1'])
        best = min(G(r, mlo + (f['z2'] - mlo) * mp.mpf(j) / nm) for j in range(nm + 1))
        if worst is None or best > worst[0]: worst = (best, r)
    return worst, f   # worst = max over r of (min over hull of G); > 0 means D1 fails at that r
if __name__ == '__main__':
    p = setup(mp.mpf(17) / 24, mp.mpf(55) / 432, 4)
    for s in sys.argv[1:]:
        (w, r), f = check(p, s)
        print(s, 'max_r min_m G =', mp.nstr(w, 6), 'at r-rp =', mp.nstr(r - f['rp'], 5), 'vb-1', mp.nstr(f['vb'] - 1, 5), flush=True)
