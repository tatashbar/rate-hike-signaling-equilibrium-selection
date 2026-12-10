"""Iterated NWBR (never a weak best response) and iterated D2 at an off-path rate, on a type grid.
Responses are belief means m in the current hull M. For type z: weak set W=[l,h] cap M, indifference set E={l,h} cap M,
strict set S=(l,h) cap M.  D2: delete z if W is covered by the union of S_z' (z' alive, z' != z).
NWBR: delete z if every point of E lies in some S_z' (z' alive, z' != z).  Iterate on hulls as for D1.
Survival: some m in the final hull deters every type."""
import numpy as np, sys
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..', '..', 'selC', 'iterselect')]
from iterd1 import intervals, best_deterrence
def _cover_point(cl, ch, p, tol, self_idx=None):
    # is p strictly inside some (cl, ch)? (excluding self) -> vectorised over p
    order = np.argsort(cl); cls, chs = cl[order], ch[order]
    # best (max h) among intervals with l < p - tol; need also second best to exclude self
    k = np.searchsorted(cls, p - tol, side='left')
    rm = np.maximum.accumulate(chs)
    best = np.where(k > 0, rm[np.maximum(k - 1, 0)], -np.inf)
    return best > p + tol
def nwbr_round(l, h, alive, M, kind, tol=1e-12):
    wl = np.maximum(l, M[0]); wh = np.minimum(h, M[1])
    weak = alive & (wl <= wh)
    sne = alive & (l < M[1]) & (h > M[0]) & (h - l > tol)
    if not sne.any(): return None
    keep = np.zeros(len(l), bool); idx = np.where(weak)[0]
    if len(idx) == 0: return keep
    cand = np.where(sne)[0]; cl, ch = l[cand], h[cand]
    if kind == 'nwbr':
        # covering by others: a type's own interval never strictly contains its own endpoints, so no exclusion needed
        for i in idx:
            pts = [p for p in (l[i], h[i]) if M[0] - tol <= p <= M[1] + tol]
            if not pts: continue           # strictly gains everywhere in M: dropped (deterrence fails anyway)
            cov = _cover_point(cl, ch, np.array(pts), tol)
            keep[i] = not cov.all()
    else:  # D2: union of open strict sets covers [wl, wh]
        order = np.argsort(cl); cls, chs = cl[order], ch[order]
        # merge into disjoint open unions
        ul, uh = [], []
        for a_, b_ in zip(cls, chs):
            if ul and a_ < uh[-1] - tol: uh[-1] = max(uh[-1], b_)
            else: ul.append(a_); uh.append(b_)
        ul, uh = np.array(ul), np.array(uh)
        for i in idx:
            j = np.searchsorted(ul, wl[i] - tol, side='left') - 1
            covered = j >= 0 and ul[j] < wl[i] - tol and uh[j] > wh[i] + tol
            # (own interval is included in the union; exclude it by checking with own removed when it matters)
            if covered:
                m = np.ones(len(cand), bool); m[np.where(cand == i)[0]] = False
                c2l, c2h = cl[m], ch[m]; o = np.argsort(c2l); a2, b2 = c2l[o], c2h[o]; ul2, uh2 = [], []
                for a_, b_ in zip(a2, b2):
                    if ul2 and a_ < uh2[-1] - tol: uh2[-1] = max(uh2[-1], b_)
                    else: ul2.append(a_); uh2.append(b_)
                ul2, uh2 = np.array(ul2), np.array(uh2); j = np.searchsorted(ul2, wl[i] - tol, side='left') - 1
                covered = j >= 0 and ul2[j] < wl[i] - tol and uh2[j] > wh[i] + tol
            keep[i] = not covered
    return keep
def iterate_k(B, C, a, r, z, U, lo, hi, kind, maxit=40):
    l, h = intervals(B, C, a, r, z, U); alive = np.ones(len(z), bool); M = (lo, hi)
    for _ in range(maxit):
        keep = nwbr_round(l, h, alive, M, kind)
        if keep is None or not keep.any(): break
        zs = z[keep]; newM = (zs.min(), zs.max())
        if keep.sum() == alive.sum() and newM == M: break
        alive, M = keep, newM
    return M
def survives(P, kind, n=1501, iter_k=6, extra_rates=None):
    g = P.g; zs, r, m = P.grid(n); U = g.L(r, m, zs); ok = tot = 0; worst = -np.inf
    rates = []
    for a_, b_ in P.gaps():
        rates += [a_ + (b_ - a_)*f for f in np.r_[np.geomspace(1e-6, 0.5, iter_k//2), 1 - np.geomspace(1e-6, 0.5, iter_k//2)]]
    if extra_rates is not None: rates += list(extra_rates)
    for x in rates:
        M = iterate_k(g.B, g.C, g.a, x, zs, U, P.lo, P.hi, kind); gg, _ = best_deterrence(g.B, g.C, g.a, x, zs, U, M, nm=200)
        tot += 1; ok += gg <= 1e-13; worst = max(worst, gg)
    return ok, tot, worst
