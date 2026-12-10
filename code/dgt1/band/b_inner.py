"""(b) Signs of the jump in P at a pool edge zbar=1>0, D>1, by shape, with the equilibrium-edge conditions imposed:
 single crossing at the edge (higher types take the higher-m action): r_H - r_L > C (m_H - m_L)  <=>  de < 0;
 local SOC on the separating stretch: r'(zbar) >= C  <=>  rho <= cFI or rho >= B  (a_lemmaB.py [4]).
Shapes: 'above' = separating point above the pool (pool below, m_pool < zbar); 'below' = separating point below the pool.
Also pool-to-pool jumps with single crossing. Explicit examples are re-checked in exact arithmetic (sympy)."""
import numpy as np, sympy as sp, json
from collections import Counter, defaultdict
rng = np.random.default_rng(3)
tot = Counter(); neg = Counter(); pos = Counter(); ex = defaultdict(dict)
def rcls(rho, s, cf, B):
    if rho < s: return 'rho<1+C'
    if rho < cf: return '1+C<rho<cFI'
    if rho < B: return 'cFI<rho<B (SOC fails)'
    return 'rho>=B'
for it in range(800000):
    D = 1 + rng.exponential(1.0); C = rng.uniform(0, 1.5); B = C + D; a = np.exp(rng.uniform(np.log(.02), np.log(20)))
    s = 1 + C; cf = (B + a*s)/(1 + a); z = 1.0
    u = rng.random()
    rho = (rng.uniform(-2, 1)*s if u < .3 else rng.uniform(s, cf) if u < .5 else rng.uniform(cf, B) if u < .6 else B + rng.exponential(1.5))
    rS = rho*z; U = (B*z - rS)**2 + a*(s*z - rS)**2
    where = 'above' if rng.random() < .5 else 'below'
    m = z*(1 - rng.exponential(.7)) if where == 'above' else z*(1 + rng.exponential(.5))
    A2 = 1 + a; A1 = -2*(B*m + a*(z + C*m)); A0 = (B*m)**2 + a*(z + C*m)**2 - U; d = A1*A1 - 4*A2*A0
    if d < 0: continue
    for rp in ((-A1 + np.sqrt(d))/(2*A2), (-A1 - np.sqrt(d))/(2*A2)):
        if where == 'above': rH, mH, rL, mL = rS, z, rp, m
        else: rH, mH, rL, mL = rp, m, rS, z
        if not (rH - rL > C*(mH - mL) + 1e-9): continue      # single crossing
        dP = (B*mH - rH) - (B*mL - rL)
        k = (where, rcls(rho, s, cf, B)); tot[k] += 1
        if dP < -1e-9: neg[k] += 1; ex[k].setdefault('neg', (B, C, a, rho, m, where))
        elif dP > 1e-9: pos[k] += 1; ex[k].setdefault('pos', (B, C, a, rho, m, where))
print('Edge shapes (single crossing imposed):')
for k in sorted(tot): print('  S %-5s pool, %-24s draws %7d  dP<0: %7d  dP>0: %7d' % (k[0], k[1], tot[k], neg[k], pos[k]))
# pool-to-pool with single crossing
n = bad = 0; expp = {}
for _ in range(300000):
    D = 1 + rng.exponential(1.0); C = rng.uniform(0, 1.5); B = C + D; a = np.exp(rng.uniform(np.log(.02), np.log(20))); z = 1.0
    m0 = z*(1 - rng.exponential(.7)); r0 = rng.normal(0, 2); U = (B*m0 - r0)**2 + a*(z + C*m0 - r0)**2
    m1 = z*(1 + rng.exponential(.5))
    A2 = 1 + a; A1 = -2*(B*m1 + a*(z + C*m1)); A0 = (B*m1)**2 + a*(z + C*m1)**2 - U; d = A1*A1 - 4*A2*A0
    if d < 0: continue
    for r1 in ((-A1 + np.sqrt(d))/(2*A2), (-A1 - np.sqrt(d))/(2*A2)):
        if not (r1 - r0 > C*(m1 - m0) + 1e-9): continue
        n += 1; dP = (B*m1 - r1) - (B*m0 - r0)
        if dP < -1e-9: bad += 1; expp.setdefault('neg', (B, C, a, m0, r0, m1))
        elif dP > 1e-9: expp.setdefault('pos', (B, C, a, m0, r0, m1))
print('Pool-to-pool (single crossing imposed): draws', n, 'dP<0:', bad)
# exact verification of explicit examples (rounded to rationals)
def exact_edge(B, C, a, rho, m, where):
    C, a, rho, m = [sp.Rational(str(round(v, 3))) for v in (C, a, rho, m)]; B = C + sp.Rational(str(round(B - float(C), 3))); z = 1; s = 1 + C; cf = (B + a*s)/(1 + a)
    rS = rho; U = (B - rS)**2 + a*(s - rS)**2; x = sp.symbols('x'); out = []
    for rp in sp.solve(sp.Eq((B*m - x)**2 + a*(z + C*m - x)**2, U), x):
        if not rp.is_real: continue
        rH, mH, rL, mL = (rS, 1, rp, m) if where == 'above' else (rp, m, rS, 1)
        sc = sp.N(rH - rL - C*(mH - mL), 30) > 0
        out.append(dict(B=str(B), C=str(C), a=str(a), rho=str(rho), m_pool=str(m), r_pool=str(sp.N(rp, 15)), cFI=float(cf), B_minus_rho=float(B - rho),
                        single_crossing=bool(sc), dr=float(rH - rL), dP=float(sp.N((B*mH - rH) - (B*mL - rL), 30))))
    return out
print('\nExplicit examples (exact arithmetic after rounding inputs to 3 decimals):')
res = {}
for k in sorted(ex):
    for sg in ('neg', 'pos'):
        if sg in ex[k]:
            o = [e for e in exact_edge(*ex[k][sg]) if e['single_crossing'] and (e['dP'] < 0) == (sg == 'neg')]
            print(' ', k, sg, json.dumps(o)); res['%s|%s|%s' % (k[0], k[1], sg)] = o
json.dump(dict(res=res, pp=expp), open('b_inner.json', 'w'), indent=1, default=float)
print('pool-to-pool examples', expp)
