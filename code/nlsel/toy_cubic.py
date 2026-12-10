"""Toy non-linear stage game with exaggerated curvature: K(z) = D z, G(z) = C z - c3 z^3 on I = [lo, hi], so that
psi = G o K^{-1} is concave for z > 0 and the bulge ell_plus is large.  One jump at b between an Up branch above and
a Low branch below, solved from local IC.  At rates r = r(b+) - eps we run iterated D1 and D2 with two-dimensional
responses (d1engine.py) and compare with Lemma S5 (round-1 survival iff r - w(t) >= gamma_lo(K(t))), Proposition S7
and condition (T) of NLSEL.tex.  Numerical check only.
Run: cd /tmp && python3 -I <path>/toy_cubic.py"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1engine import lower_hull, iterate, jump_profile, ic_violation, hull_sample, gains, zero_points

def run(D=0.5, C=1.0, c3=0.3, a=1.0, lo=0.2, hi=1.0, b=0.5, theta=0.3, N=161, epsfrac=(0.3, 0.6, 0.9, 1.1, 1.5, 2.5), nv=31):
    # the branch below b is in Low with Delta > 0, so it backfires and turns down where P = K - w reaches 0
    # (Theorem N(a)); we cut the type interval above the point where P falls to a fifth of P(b-), so that the
    # profile is increasing and incentive compatible on I.
    for _ in range(2):
        z = np.linspace(lo, hi, N); K = D*z; G = C*z - c3*z**3
        ib = int(np.argmin(np.abs(z - b))); b = z[ib]
        Delta = b - K[ib]; dmin = a*Delta/(1+a); d = (1+theta)*dmin
        w, wR, wL = jump_profile(z, K, G, a, ib, d)
        P = K - w; bad = np.where((z < b) & (P < 0.2*P[ib]))[0]
        if len(bad) == 0: break
        lo = z[bad.max()+1]
    pstar = lambda S, r: np.column_stack([r - w[S], K[S]])
    icv, U = ic_violation(z, K, w, a)
    glo = lower_hull(K, G); ellp_b = G[ib] - glo[ib]
    eG = G[ib] - G[0]; width = wR - wL
    out = dict(lo_used=float(z[0]), D=D, C=C, c3=c3, a=a, lo=lo, hi=hi, b=float(b), ell_plus_b=float(ellp_b), width=float(width),
               eG=float(eG), ic_violation=icv, runs=[])
    above = np.arange(ib+1, N)
    for f in epsfrac:
        eps = f*ellp_b
        if not (0 < eps < width): continue
        r = wR + G[ib] - eps
        # Lemma S5 prediction for round-1 survivors above b
        pred = above[(r - w[above]) >= glo[above] - 1e-14]
        # condition (T) on cl T+ (grid version)
        gb = lambda gam, kap: U[ib] - ((kap - (r - gam))**2 + a*(b - (r - gam))**2)
        gplus = r - wL
        clT = np.concatenate([[ib], pred])
        T_ok = bool(np.all(G[clT] < gplus) and np.all(gb(G[clT], K[clT]) > 0))
        # (I2)
        I2 = bool(eps <= eG or gb(G[0], K[0]) <= 0)
        res = {}
        for rule in ('D1', 'D2'):
            hist = []
            det, k, h = iterate(z, K, G, U, a, r, rule=rule, nv=nv, extra_fn=(lambda S, r=r: np.vstack([pstar(S, r), zero_points(G, K, z, U, a, r, S)])))
            res[rule] = dict(deterred=bool(det), round=k,
                             theta1_above=int(np.sum(h[0] > ib)) if len(h) else None,
                             theta1_has_b=bool(ib in h[0]) if len(h) else None,
                             theta_sizes=[int(len(x)) for x in h])
        out['runs'].append(dict(eps_over_ell=f, eps=float(eps), T_plus_pred=int(len(pred)), T_ok=T_ok, I2=I2, **res))
    return out

if __name__ == '__main__':
    res = []
    for kw in [dict(), dict(b=0.7), dict(b=0.35), dict(a=4.0), dict(a=0.25, theta=0.1), dict(c3=0.6, C=1.2, hi=0.8), dict(b=0.6, theta=1.0)]:
        o = run(**kw); res.append(o); print(json.dumps(o), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'toy_cubic.json'), 'w'), indent=1)
