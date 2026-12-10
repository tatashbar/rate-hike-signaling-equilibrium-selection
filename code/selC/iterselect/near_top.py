"""Check the v3 claim on D1-passing profiles: at the highest discontinuity b>=0 (else the lowest, reflected), at rates just
below the top of its gap, (I2) holds (b strictly loses at belief lo) and iterated D1 fails."""
import sys, json, glob, numpy as np, warnings; warnings.filterwarnings('ignore'); import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from adv_lib import Prof2
from iterd1 import iterate, best_deterrence
def check(P, nz=6001, eps=(1e-3, 1e-2, 5e-2)):
    zs, w, m, U = P.grid(nz, 120); B, C, a = P.B, P.C, P.a
    xs = [bd['x'] for bd in P.bnd]
    if max(xs) >= 0: bd = P.bnd[int(np.argmax(xs))]; Z, lo, hi, sgn = zs, P.lo, P.hi, 1
    else:
        bd0 = P.bnd[int(np.argmin(xs))]; bd = dict(x=-bd0['x'], left=tuple(-v for v in bd0['right']), right=tuple(-v for v in bd0['left']))
        Z, lo, hi, sgn = -zs[::-1], -P.hi, -P.lo, -1; U = U[::-1]
    b = bd['x']; (wL, mL), (wR, mR) = bd['left'], bd['right']; rL, rR = wL + C*mL, wR + C*b
    out = []
    for e in eps:
        r = rR - e*(rR - (wL + C*b))
        gain_lo = U[np.argmin(abs(Z - b))] - ((B*lo - r)**2 + a*(b + C*lo - r)**2)
        M, H = iterate(B, C, a, r, Z, U, lo, hi); g, _ = best_deterrence(B, C, a, r, Z, U, M, nm=300)
        out.append(dict(eps=e, I2=bool(gain_lo < 0), iter_fail=bool(g > 1e-13), hull=[float(M[0]), float(M[1])], P_R=float(P.D*mR - wR), kind='jump' if abs(mL-b)<1e-12 else 'pool top'))
    return out
if __name__ == '__main__':
    recs = []
    for f in sorted(glob.glob(_os.path.join(_HERE, 'adv2_[34]*.json'))): recs += json.load(open(f))['d1']
    n = ok = 0; bad = []
    for rec in recs:
        s = rec['s']; up = [tuple(p) for p in s['up']]; dn = [tuple(p) for p in s['down']]
        P = Prof2(s['D'], s['C'], s['a'], s['u'], s['x1'], s['x2'], up, dn, s['lo'])
        res = check(P); n += 1
        if all(o['I2'] and o['iter_fail'] for o in res): ok += 1
        else: bad.append(dict(s=s, res=res))
    print(f'{ok}/{n} D1-passing profiles: (I2) holds and iterated D1 fails at all three near-top rates')
    for bb in bad[:10]: print('  BAD', bb)
