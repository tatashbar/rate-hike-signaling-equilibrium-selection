"""Iterated D1 (and the one-round test) at the off-path rates of any Profile from mp_lib.
Same procedure as `selC/iter/iterD1b.py`: round k responses M_k = hull of survivors of round k-1 (round 1: I);
weak set W_z = [l,h] cap M_k, strict set S_z = (l,h) cap M_k; D1 deletes z if W_z is inside S_z' for one z' != z;
if every type would be deleted, stop.  The equilibrium survives at rate r iff some belief mean m in the limit hull
deters every type (max_z U(z) - L(r,m,z) <= tol)."""
import numpy as np, sys
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); sys.path[:0] = [_HERE, _os.path.join(_HERE, '..')]
def intervals(B, C, a, r, z, U):
    al = B*B + a*C*C; b1 = B*r + a*C*(r - z); g = r*r + a*(z - r)**2 - U
    disc = b1*b1 - al*g; ok = disc >= 0; sq = np.sqrt(np.where(ok, disc, 0))
    return np.where(ok, (b1 - sq)/al, np.inf), np.where(ok, (b1 + sq)/al, -np.inf)
def d1_round(l, h, alive, M):
    wl = np.maximum(l, M[0]); wh = np.minimum(h, M[1])
    nonempty = alive & (wl <= wh)
    sne = alive & (l < M[1]) & (h > M[0]) & (l < h)
    if not sne.any(): return None
    keep = np.zeros(len(l), bool); idx = np.where(nonempty)[0]
    if len(idx) == 0: return keep
    cand = np.where(sne)[0]; cl, ch = l[cand], h[cand]
    order = np.argsort(cl); cls, chs = cl[order], ch[order]; runmax = np.maximum.accumulate(chs)
    k = np.searchsorted(cls, wl[idx], side='left')
    best = np.where(k > 0, runmax[np.maximum(k - 1, 0)], -np.inf)
    keep[idx] = ~(best > wh[idx])
    return keep
def iterate(B, C, a, r, z, U, lo, hi, maxit=40):
    l, h = intervals(B, C, a, r, z, U); alive = np.ones(len(z), bool); M = (lo, hi); hulls = []
    for _ in range(maxit):
        keep = d1_round(l, h, alive, M)
        if keep is None or not keep.any(): break
        zs = z[keep]; newM = (zs.min(), zs.max()); hulls.append(newM)
        if keep.sum() == alive.sum() and newM == M: break
        alive, M = keep, newM
    return M, hulls
def best_deterrence(B, C, a, r, z, U, M, nm=600):
    ms = np.linspace(M[0], M[1], nm) if M[1] > M[0] else np.array([M[0]])
    best = np.inf; arg = None
    for mm in ms:
        g = (U - ((B*mm - r)**2 + a*(z + C*mm - r)**2)).max()
        if g < best: best, arg = g, mm
    return best, arg
def test_profile(P, nz=20001, nb=400, k=40, tol=1e-10, verbose=True):
    """Returns per-gap results: for k rates in each gap, one-round hull & deterrence, iterated hull & deterrence."""
    zs, w, m, U = P.grid(nz, nb)
    B, C, a = P.B, P.C, P.a
    out = []
    for gi, (rl, rr, x) in enumerate(P.gaps()):
        fails1 = failsI = 0; worst = None
        for r in np.linspace(rl, rr, k + 2)[1:-1]:
            M1, H = iterate(B, C, a, r, zs, U, P.lo, P.hi, maxit=1)
            g1, _ = best_deterrence(B, C, a, r, zs, U, M1)
            MI, HI = iterate(B, C, a, r, zs, U, P.lo, P.hi)
            gI, mI = best_deterrence(B, C, a, r, zs, U, MI)
            fails1 += g1 > tol; failsI += gI > tol
            if gI > tol and worst is None: worst = dict(r=r, hull=MI, rounds=len(HI), gain=gI)
        out.append(dict(gap=gi, r=(rl, rr), at=x, one_round_fails=fails1, iter_fails=failsI, rates=k, first_iter_fail=worst))
        if verbose: print('  gap %d (%.5f,%.5f) at z=%.4f: one-round D1 fails %d/%d, iterated D1 fails %d/%d %s' % (
            gi, rl, rr, x, fails1, k, failsI, k, '' if worst is None else 'e.g. r=%.5f hull [%.5f,%.5f] after %d rounds, best gain %.2e' % (
                worst['r'], worst['hull'][0], worst['hull'][1], worst['rounds'], worst['gain'])))
    return out
