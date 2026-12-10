"""Jump equilibria: separating profiles with jumps (the family of Prop 13 and random ones).
Profile: odd, w = u_- z on (-x, x), jump at +-x to the other root of F_x(w) = F_x(u_- x), Up branch (local IC) above,
mirror below.  Tests one-round D1 and iterated D1 in the gap at x, and the hypotheses of the jump proposition."""
import sys, numpy as np
from scipy.integrate import solve_ivp
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
from mp_lib import roots, d1_fails
from iterd1 import iterate, best_deterrence, intervals
class JP:  # minimal object with the attributes d1_fails needs
    pass
def build(B, C, a, x, n=8001, nb=300):
    D = B - C; um, u0, up = roots(D, a)
    wL = um*x; wR = 2*u0*x - wL
    f = lambda z, w: [D*(D*z - w[0])/((D*z - w[0]) + a*(z - w[0]))]
    ev = lambda z, w: (D*z - w[0]) + a*(z - w[0]); ev.terminal = True
    so = solve_ivp(f, [x, 1.0], [wR], dense_output=True, method='DOP853', rtol=1e-12, atol=1e-14, events=ev)
    if so.status != 0: return None
    zs = np.unique(np.concatenate([np.linspace(-1, 1, n), x - np.geomspace(1e-10, 2e-2, nb), x + np.geomspace(1e-10, 2e-2, nb),
                                   -x - np.geomspace(1e-10, 2e-2, nb), -x + np.geomspace(1e-10, 2e-2, nb), [x, -x]]))
    zs = zs[(zs >= -1) & (zs <= 1)]
    w = np.where(abs(zs) < x, um*zs, np.sign(zs)*so.sol(np.minimum(abs(zs), 1.0))[0])
    w[np.isclose(zs, x)] = wR; w[np.isclose(zs, -x)] = -wR
    U = (D*zs - w)**2 + a*(zs - w)**2
    P = JP(); P.B, P.C, P.a, P.D, P.lo, P.hi = B, C, a, D, -1.0, 1.0
    mono = np.all(np.diff(w + C*zs) >= -1e-12)
    return P, zs, U, dict(wL=wL, wR=wR, rL=wL + C*x, rR=wR + C*x, PR=D*x - wR, PaQ=(D*x - wR) + a*(x - wR), mono=mono, up=up, um=um)
def test(B, C, a, x, k=30, verbose=True):
    out = build(B, C, a, x)
    if out is None: return None
    P, zs, U, info = out
    rates = np.linspace(info['rL'], info['rR'], k + 2)[1:-1]
    f1 = d1_fails(P, zs, U, rates)
    fI = 0; I2 = True
    for r in rates:
        M, H = iterate(P.B, P.C, P.a, r, zs, U, -1, 1); g, _ = best_deterrence(P.B, P.C, P.a, r, zs, U, M, nm=200)
        fI += g > 1e-10
        Ux = (P.D*x - info['wR'])**2 + P.a*(x - info['wR'])**2
        l, h = intervals(P.B, P.C, P.a, r, np.array([x]), np.array([Ux])); I2 &= l[0] >= -1
    res = dict(one_round_fails=len(f1), iter_fails=fI, k=k, I2=bool(I2), PR=info['PR'], mono=bool(info['mono']))
    if verbose: print('B=%.3f C=%.3f a=%.3f x=%.3f: monotone r %s, P_R=%.4f, one-round D1 fails %d/%d, iterated D1 fails %d/%d, (I2) %s' % (
        B, C, a, x, res['mono'], res['PR'], res['one_round_fails'], k, fI, k, I2))
    return res
if __name__ == '__main__':
    test(4/5, 19/25, 1/4, 2/5)
    rng = np.random.default_rng(5); tot = Counter = {}
    stats = dict(built=0, mono=0, d1=0, d1_iter_survive=0, d1_I2=0, pred_fail=0)
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
        D = rng.uniform(0.01, 0.95); C = D*10**rng.uniform(-1, 1.7); a = 10**rng.uniform(-1.5, 1); x = rng.uniform(0.05, 0.9)
        r = test(D + C, C, a, x, k=16, verbose=False)
        if r is None: continue
        stats['built'] += 1
        if not r['mono']: continue
        stats['mono'] += 1
        if r['one_round_fails'] > 0: continue
        stats['d1'] += 1; stats['d1_I2'] += r['I2']; stats['pred_fail'] += (r['iter_fails'] == r['k']); stats['d1_iter_survive'] += (r['iter_fails'] == 0)
        print('D1 jump eq: D=%.3f C/D=%.2f a=%.3f x=%.3f  P_R=%.3f  iterated D1 fails %d/%d  (I2) %s' % (D, C/D, a, x, r['PR'], r['iter_fails'], r['k'], r['I2']))
    print(stats)
