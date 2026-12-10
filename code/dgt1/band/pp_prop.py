"""Certificate for Proposition PP (pool-to-pool boundary kills D1), checked on every built profile.
At a boundary type b between adjacent pools A=(rA,mA) below and B=(rB,mB) above, with wA = rA - C mA < wB = rB - C mB:
if some r' in (wA + C hi, wB + C lo) has L(r', b, b) < U(b), then the profile fails D1 at r'
(every other type is beaten by b at every belief in [lo, hi], so the D1 belief is b, and b strictly gains).
Run: python3 pp_prop.py FILE.json [FILE2.json ...]"""
import sys, json, numpy as np
from collections import Counter
def cert(x):
    B, C, a, lo, hi = x['B'], x['C'], x['a'], x['lo'], x['hi']; ps = x['pieces']; found = []
    for p, q in zip(ps[:-1], ps[1:]):
        if p['kind'] != 'pool' or q['kind'] != 'pool': continue
        b = q['z0']; rA, mA, rB, mB = p['r'], p['m'], q['r'], q['m']; wA, wB = rA - C*mA, rB - C*mB
        U = (B*mA - rA)**2 + a*(b + C*mA - rA)**2
        # roots of L(r, b, b) = U
        A2 = 1 + a; A1 = -2*(B*b + a*(1 + C)*b); A0 = (B*b)**2 + a*((1 + C)*b)**2 - U; d = A1*A1 - 4*A2*A0
        if d <= 0: continue
        rm, rp_ = (-A1 - np.sqrt(d))/(2*A2), (-A1 + np.sqrt(d))/(2*A2)
        lo_r, hi_r = max(rm, wA + C*hi), min(rp_, wB + C*lo)
        if lo_r < hi_r: found.append(dict(b=b, rate=0.5*(lo_r + hi_r)))
    return found
if __name__ == '__main__':
    c = Counter()
    for f in sys.argv[1:]:
        for x in json.load(open(f)):
            if x.get('status') in (None, 'summary', 'ic') or 'pieces' not in x: continue
            n_pp = sum(1 for p, q in zip(x['pieces'][:-1], x['pieces'][1:]) if p['kind'] == 'pool' and q['kind'] == 'pool')
            if n_pp == 0: continue
            k = cert(x); c['profiles with a pool-pool boundary'] += 1; c['certified to fail D1'] += bool(k)
            c['certified but passed the coarse D1 scan'] += bool(k) and x['status'] == 'D1'
            c['passed coarse D1'] += x['status'] == 'D1'
    print(dict(c))
