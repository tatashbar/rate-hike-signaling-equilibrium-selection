# Iterated D1 / D2 / NWBR at one off-path rate, on a type grid (CHECKS_38). Written from scratch; no project code.
# Stage loss L(r,m,z) = (B m - r)^2 + a (z + C m - r)^2.  Gain g_z(m) = U(z) - L(r,m,z) is a concave quadratic in m,
# so W_z = {g_z >= 0} = [l_z, u_z] (or empty) and S_z = (l_z, u_z).
# Round k: M = conv(cl Theta_{k-1}) = [Mlo, Mhi].  For z in Theta_{k-1}, W = W_z cap M = [A, Z].
#   D1   deletes z if W empty, or W subset S_z' for one z' != z in the deleter set.
#   D2   deletes z if W empty, or W subset union_{z' != z} S_z'.
#   NWBR deletes z if {m in M : g_z(m) = 0} subset union_{z' != z} S_z'   (vacuous if that set is empty).
# Deleter set: 'I' (all types) or 'T' (Theta_{k-1}).  If a round would delete every type, stop and keep Theta.
# Deterred iff min over m in final M of E(m) = max_{z in I} g_z(m) is <= 0.
import numpy as np


class RangeMax:
    def __init__(self, v):
        self.t = [v.copy()]
        k = 1
        while 2 * k <= len(v):
            p = self.t[-1]; self.t.append(np.maximum(p[:-k], p[k:])); k *= 2

    def q(self, i, j):  # max of v[i..j] inclusive, vectorised; -inf where i > j
        i = np.asarray(i); j = np.asarray(j); out = np.full(i.shape, -np.inf)
        ok = i <= j
        if ok.any():
            ii, jj = i[ok], j[ok]; ln = jj - ii + 1
            lev = np.floor(np.log2(ln)).astype(int)
            res = np.empty(len(ii))
            for L in np.unique(lev):
                s = lev == L; t = self.t[L]; res[s] = np.maximum(t[ii[s]], t[jj[s] - (1 << L) + 1])
            out[ok] = res
        return out


class Deleters:
    """Open intervals (l,u) of the deleter set, sorted by l; query max{u' : l' < p, z' != z}."""
    def __init__(self, l, u, ids):
        o = np.argsort(l, kind='stable'); self.ls = l[o]; self.us = u[o]; self.ids = ids[o]
        n = len(o)
        self.pos = {}  # id -> position
        self.posarr = np.full(int(ids.max()) + 1 if n else 1, -1); self.posarr[self.ids] = np.arange(n)
        self.pm = np.maximum.accumulate(self.us) if n else np.array([])
        self.pa = np.maximum.accumulate(np.where(self.us == self.pm, np.arange(n), 0)) if n else np.array([], int)
        self.rm = RangeMax(self.us) if n else None

    def pmex(self, p, zid):
        p = np.asarray(p, float); n = len(self.ls)
        if n == 0:
            return np.full(p.shape, -np.inf)
        k = np.searchsorted(self.ls, p, side='left')
        out = np.where(k > 0, self.pm[np.maximum(k - 1, 0)], -np.inf)
        arg = np.where(k > 0, self.pa[np.maximum(k - 1, 0)], -1)
        zpos = np.where(zid < len(self.posarr), self.posarr[np.minimum(zid, len(self.posarr) - 1)], -1)
        clash = (k > 0) & (arg == zpos) & (zpos >= 0)
        if clash.any():
            zp = zpos[clash]; kk = k[clash]
            before = np.where(zp > 0, self.pm[np.maximum(zp - 1, 0)], -np.inf)
            after = self.rm.q(zp + 1, kk - 1)
            out[clash] = np.maximum(before, after)
        return out


def intervals(B, C, a, r, zs, U):
    al = B * B + a * C * C
    be = -2 * B * r + 2 * a * C * (zs - r)
    ga = r * r + a * (zs - r) ** 2 - U
    disc = be * be - 4 * al * ga
    has = disc >= 0
    sq = np.sqrt(np.maximum(disc, 0))
    l = np.where(has, (-be - sq) / (2 * al), np.inf); u = np.where(has, (-be + sq) / (2 * al), -np.inf)
    return l, u


def gains(B, C, a, r, m, zs, U):
    return U - ((B * m - r) ** 2 + a * (zs + C * m - r) ** 2)


def envelope(B, C, a, r, ms, zs, U, chunk=64):
    ms = np.atleast_1d(ms); out = np.empty(len(ms)); arg = np.empty(len(ms), int)
    for i in range(0, len(ms), chunk):
        mm = ms[i:i + chunk, None]
        G = U[None, :] - ((B * mm - r) ** 2 + a * (zs[None, :] + C * mm - r) ** 2)
        j = G.argmax(1); out[i:i + chunk] = G[np.arange(len(j)), j]; arg[i:i + chunk] = j
    return out, arg


def min_envelope(B, C, a, r, Mlo, Mhi, zs, U, nm=401):
    if Mhi - Mlo < 1e-14:
        e, j = envelope(B, C, a, r, np.array([0.5 * (Mlo + Mhi)]), zs, U); return float(e[0]), 0.5 * (Mlo + Mhi), int(j[0])
    ms = np.linspace(Mlo, Mhi, nm); E, J = envelope(B, C, a, r, ms, zs, U)
    best = (float(E.min()), float(ms[E.argmin()]), int(J[E.argmin()]))
    # golden refinement around the 3 smallest grid minima
    for i in np.argsort(E)[:3]:
        lo_, hi_ = ms[max(i - 1, 0)], ms[min(i + 1, nm - 1)]
        for _ in range(60):
            x1 = lo_ + 0.382 * (hi_ - lo_); x2 = lo_ + 0.618 * (hi_ - lo_)
            e1 = envelope(B, C, a, r, np.array([x1]), zs, U)[0][0]; e2 = envelope(B, C, a, r, np.array([x2]), zs, U)[0][0]
            if e1 < e2: hi_ = x2
            else: lo_ = x1
        x = 0.5 * (lo_ + hi_); e, j = envelope(B, C, a, r, np.array([x]), zs, U)
        if e[0] < best[0]: best = (float(e[0]), float(x), int(j[0]))
    return best


_EC = {}


def iterate(B, C, a, r, zs, U, lo, hi, crit='D1', dset='I', maxround=60, record=False):
    n = len(zs); ids = np.arange(n)
    l, u = intervals(B, C, a, r, zs, U)
    nonempty = l <= u
    theta = np.ones(n, bool); Mlo, Mhi = lo, hi; hist = []
    for k in range(1, maxround + 1):
        dmask = (nonempty & theta) if dset == 'T' else nonempty
        dl = Deleters(l[dmask], u[dmask], ids[dmask])
        A = np.maximum(l, Mlo); Z = np.minimum(u, Mhi)
        cand = theta.copy(); dele = np.zeros(n, bool)
        empty = cand & ~(A <= Z); dele |= empty
        live = np.where(cand & (A <= Z))[0]
        if crit == 'D1':
            q = dl.pmex(A[live], live); dele[live] = q > Z[live]
        elif crit == 'D2':
            p = A[live].copy(); act = np.ones(len(live), bool); cov = np.zeros(len(live), bool)
            for _ in range(100000):
                if not act.any(): break
                ia = np.where(act)[0]; q = dl.pmex(p[ia], live[ia])
                done = q > Z[live[ia]]; cov[ia[done]] = True; act[ia[done]] = False
                stuck = (~done) & (q <= p[ia]); act[ia[stuck]] = False
                mv = (~done) & (~stuck); p[ia[mv]] = q[mv]
            dele[live] = cov
        elif crit == 'NWBR':
            ok = np.ones(len(live), bool)
            for ends in (l, u):
                e = ends[live]; inM = (e >= Mlo) & (e <= Mhi)
                if inM.any():
                    q = dl.pmex(e[inM], live[inM]); idx = np.where(inM)[0]; ok[idx[q <= e[inM]]] = False
            dele[live] = ok
        newtheta = theta & ~dele
        if not newtheta.any():
            hist.append(dict(round=k, note='would delete all; stop', n=int(theta.sum())))
            break
        nMlo, nMhi = float(zs[newtheta].min()), float(zs[newtheta].max())
        hist.append(dict(round=k, n=int(newtheta.sum()), M=(nMlo, nMhi)))
        if newtheta.sum() == theta.sum():
            break
        theta = newtheta; Mlo, Mhi = max(nMlo, lo), min(nMhi, hi)
    key = (r, Mlo, Mhi, len(zs))
    if key not in _EC:
        if any(k_[0] != r for k_ in _EC): _EC.clear()
        _EC[key] = min_envelope(B, C, a, r, Mlo, Mhi, zs, U)
    e, mstar, j = _EC[key]
    return dict(M=(Mlo, Mhi), ntheta=int(theta.sum()), rounds=hist, minE=e, m_at=mstar, z_at=float(zs[j]),
                deterred=bool(e <= 1e-13), theta=theta if record else None)
