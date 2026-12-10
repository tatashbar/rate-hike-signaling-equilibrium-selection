"""Residual shape R3 (complex case): Riley-bottom (gamma_lo continued past 0) on [lo, za) with za > 0, a pool (rp, mp) on [za, zb],
gamma_hi on (zb, hi]. Built from (za, mp, root); zb from the Riley condition at hi. Test IC, D1, iterated D1, NWBR; jump signs."""
import sys, json, numpy as np
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from multiprocessing import Pool
from dlib import *; from dgt1 import riley_half, sample; from nwbr import survives
class R3:
    def __init__(self, g, lo, hi, za, mp, root, RB):
        self.g, self.lo, self.hi, self.za, self.mp = g, lo, hi, za, mp; self.ok = False; self.RB = RB
        ra = float(np.interp(za, RB[1], RB[0])); Ua = g.L(ra, za, za)
        B, C, a = g.B, g.C, g.a; A2 = 1 + a; A1 = -2*(B*mp + a*(za + C*mp)); A0 = (B*mp)**2 + a*(za + C*mp)**2 - Ua; d = A1*A1 - 4*A2*A0
        if d < 0: return
        rp = (-A1 + np.sqrt(d))/(2*A2) if root == 'hi' else (-A1 - np.sqrt(d))/(2*A2)
        if rp <= ra: return
        ends = solve_end(g, rp, mp, hi, 'lo', max(mp, za) + 1e-6, hi*0.999)
        if not ends: return
        zb, rb = ends[0]; up = tail_arrays(g, rb, zb)
        if up is None: return
        self.rp, self.ra, self.zb, self.rb, self.up = rp, ra, zb, rb, up; self.ok = True
    def grid(self, n=1501, nb=120):
        zs = np.unique(np.r_[np.linspace(self.lo, self.hi, n), self.zb + np.geomspace(1e-10, 1e-2, nb), self.za - np.geomspace(1e-10, 1e-2, nb),
                             self.zb - np.geomspace(1e-10, 1e-2, nb), self.za + np.geomspace(1e-10, 1e-2, nb), self.za, self.zb])
        zs = zs[(zs >= self.lo) & (zs <= self.hi)]; r = np.full_like(zs, self.rp); m = np.full_like(zs, self.mp)
        u = zs > self.zb; r[u] = np.interp(zs[u], self.up[1], self.up[0]); m[u] = zs[u]
        d = zs < self.za; r[d] = np.interp(zs[d], self.RB[1], self.RB[0]); m[d] = zs[d]
        return zs, r, m
    def gaps(self): return [(self.ra, self.rp), (self.rp, self.rb)]
def job(args):
    (B, C, a), fza, t, root = args; g = Game(B, C, a); lo = -1.0
    so = riley_half(g, lo, stop_kB=True)
    if not len(so.t_events[1]): return dict(B=B, status='noRB')
    zst = so.y_events[1][0][1]
    if zst <= 0: return dict(B=B, status='noRB')
    za = fza*zst; sb = riley_half(g, lo, zstop=za*1.0000001); r, m = sample(sb, 20000); o = np.argsort(m); r, m = r[o], m[o]; k = np.r_[True, np.diff(m) > 1e-14]
    RB = (r[k], m[k])
    hi = 1.0; mp = za + t*(min(hi, 3*za) - za)
    P = R3(g, lo, hi, za, mp, root, RB)
    if not P.ok: return dict(B=B, C=C, a=a, za=za, mp=mp, root=root, status='unbuilt')
    if not (P.za < P.mp < P.zb): return dict(B=B, C=C, a=a, za=za, mp=mp, root=root, status='mp_out')
    ev = evaluate(P, n=1501, k=10, nout=16, iter_k=6)
    pa = B*za - P.ra; pp = B*mp - P.rp; pb = B*P.zb - P.rb
    rec = dict(B=B, C=C, a=a, za=za, zb=P.zb, mp=mp, rp=P.rp, root=root, rho_a=P.ra/za, cFI=g.cFI, low_jump_backfires=bool(pp > pa), up_jump_backfires=bool(pb > pp),
               **{kk: (v if isinstance(v, str) else bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for kk, v in ev.items()})
    if ev['status'] == 'D1': rec['nwbr'] = '%d/%d' % survives(P, 'nwbr')[:2]
    return rec
if __name__ == '__main__':
    pts = [(1.6, .1, 1.), (2.5, .3, 3.), (1.3, .1, .3), (1.97, .55, .06), (1.8, .5, .5), (2.12, .62, .11)]
    jobs = [(p, fza, t, root) for p in pts for fza in (0.05, 0.2, 0.5, 0.9) for t in (0.1, 0.4, 0.8) for root in ('lo', 'hi')]
    out = []
    with Pool(4) as pool:
        for o in pool.imap_unordered(job, jobs): out.append(o); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
    json.dump(out, open('r3.json', 'w'))
    from collections import Counter; print('done', Counter((x['status'], x.get('iter_survives')) for x in out))
