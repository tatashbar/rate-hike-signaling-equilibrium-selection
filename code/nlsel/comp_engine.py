"""Iterated D1 and D2 with two-dimensional responses at jump profiles built on the computed non-linear stage games
(code/gap_calib/out/nl_*.json, through the solver's own stage(), see nl_stage.py).  For each game we take the
through-zero prior p = 0 and the anchored prior p = 2 (reflected when Delta < 0 so that Delta(b) > 0), a jump at
b = m0 + 1 (p = 0) or at the middle of I (p = 2), an Up branch above b and a Low branch below it solved from local IC,
and run iterated D1 and D2 at rates r = r(b+) - eps.  The branch below b backfires and turns down, so the type
interval is cut where P = K - w falls to a fifth of P(b-) (the restricted game is again a game under Assumption NL),
and above at b + 1.  We compare the round-1 survivors above b with Lemma S5 and check (I1), (I2), (T).
Numerical check only.  Run: cd /tmp && python3 -I <path>/comp_engine.py"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nl_stage import Game
from d1engine import lower_hull, iterate, jump_profile, ic_violation, zero_points, hull_sample, gains
OUT = os.path.dirname(os.path.abspath(__file__))
files = sorted(f for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gap_calib', 'out', 'nl_*.json')) if 'grid' not in f)

def one(zf, Kf, Gf, a, bz, theta=0.3, stride=2, span=1.0):
    lo, hi = zf[0], zf[-1]
    for _ in range(3):
        sel = (zf >= lo) & (zf <= min(hi, bz + span)); z = zf[sel][::stride]; K = Kf[sel][::stride]; G = Gf[sel][::stride]
        ib = int(np.argmin(np.abs(z - bz))); b = z[ib]
        Dl = b - K[ib]; d = (1+theta)*a*Dl/(1+a)
        w, wR, wL = jump_profile(z, K, G, a, ib, d)
        P = K - w; bad = np.where((z < b) & (P < 0.2*P[ib]))[0]
        if len(bad) == 0: break
        lo = z[min(bad.max()+1, ib-2)]
    icv, U = ic_violation(z, K, w, a)
    glo = lower_hull(K, G); ell = G[ib] - glo[ib]; width = wR - wL; eG = G[ib] - G[0]
    above = np.arange(ib+1, len(z))
    rows = []
    epss = sorted(set([e for e in (0.5*ell, 2*ell, 10*ell, 0.25*width, 0.75*width) if 0 < e < width]))
    for eps in epss:
        r = wR + G[ib] - eps
        pred = above[(r - w[above]) >= glo[above]]
        gb = lambda gam, kap: U[ib] - ((kap - (r - gam))**2 + a*(b - (r - gam))**2)
        clT = np.concatenate([[ib], pred]); T_ok = bool(np.all(G[clT] < r - wL) and np.all(gb(G[clT], K[clT]) > 0))
        I2 = bool(eps <= eG or gb(G[0], K[0]) <= 0)
        ex = lambda S, r=r: np.vstack([np.column_stack([r - w[S], K[S]]), zero_points(G, K, z, U, a, r, S, nk=80)])
        res = {}
        for rule in ('D1', 'D2'):
            det, k, h = iterate(z, K, G, U, a, r, rule=rule, nk=150, nv=21, extra_fn=ex)
            res[rule] = dict(deterred=bool(det), round=k, above=int(np.sum(h[0] > ib)) if len(h) else None,
                             has_b=bool(ib in h[0]) if len(h) else None, sizes=[int(len(x)) for x in h])
        rows.append(dict(eps=float(eps), eps_over_ell=float(eps/ell) if ell > 0 else None, pred_above=int(len(pred)),
                         T_ok=T_ok, I2=I2, **res))
    return dict(b=float(b), lo_used=float(z[0]), hi_used=float(z[-1]), ntypes=len(z), Delta_b=float(Dl), ell_plus=float(ell),
                width=float(width), eG=float(eG), ic_violation=icv, rows=rows)

allres = []
for f in files:
    g = Game(f); a = g.a
    for pidx, label in ((g.NP//2, 'p0'), (int(np.argmin(np.abs(g.ps - 2.0))), 'p2')):
        S = g.stage_at(pidx); z, H, G = S['z'], S['H'], S['G']; K = H - G; Dl = z - K
        if Dl.max() <= 0:        # anchored at hi: reflect, (z, H, G) -> (-z, -H(-z), -G(-z))
            z, K, G = -z[::-1], -K[::-1], -G[::-1]; Dl = z - K; refl = True
        else:
            refl = False
        if Dl.min() < 0:
            m0 = np.interp(0, Dl, z); bz = m0 + min(1.0, 0.5*(z[-1] - m0))
        else:
            bz = 0.5*(z[0] + z[-1])
        o = one(z, K, G, a, bz)
        o.update(src=g.src, a=a, prior=float(g.ps[pidx]), kind=S['kind'], reflected=refl)
        allres.append(o)
        brief = [(None if r['eps_over_ell'] is None else round(r['eps_over_ell'], 2), round(r['eps'], 6), r['pred_above'], r['D1']['above'], r['D1']['deterred'], r['D2']['deterred'], r['T_ok'], r['I2']) for r in o['rows']]
        print(o['src'], label, o['kind'], 'refl' if refl else '', 'b=%.3f ell+=%.2e width=%.3f icv=%.1e n=%d' % (o['b'], o['ell_plus'], o['width'], o['ic_violation'], o['ntypes']), brief, flush=True)
json.dump(allres, open(os.path.join(OUT, 'comp_engine.json'), 'w'), indent=1)
