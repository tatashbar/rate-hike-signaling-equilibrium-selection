import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # sibling modules
"""Independent D>1 profile builder + tests (no project code). Loss L=(Bm-r)^2+a(z+Cm-r)^2, P=Bm-r.
import warnings; warnings.filterwarnings("ignore")
Separating play lies on orbits of the linear field x'=Ax, x=(r,m): r'=alpha m-(B+aC) r, m'=(1+a)(cFI m - r).
Orbits are computed exactly with the eigen-decomposition of A (no ODE solver)."""
import numpy as np, itlib
from scipy.optimize import brentq
class G:
    def __init__(s, B, C, a):
        s.B, s.C, s.a = B, C, a; s.D = B - C; s.cFI = (B + a*(1 + C))/(1 + a); s.s = 1 + C
        s.alpha = B*B + a*C*(1 + C)
        s.A = np.array([[-(B + a*C), s.alpha], [-(1 + a), (1 + a)*s.cFI]])
        w, V = np.linalg.eig(s.A.astype(complex)); s.w, s.V, s.Vi = w, V, np.linalg.inv(V)
        s.real = a >= 4*s.D*(s.D - 1)
        s.kappa = kappa(s.D, a)
    def L(s, r, m, z): return (s.B*m - r)**2 + s.a*(z + s.C*m - r)**2
    def flow(s, x0, t):
        t = np.atleast_1d(t); c = s.Vi @ np.asarray(x0, complex)
        X = (s.V[:, :, None]*(c[:, None]*np.exp(np.outer(s.w, t)))[None, :, :]).sum(1)
        return X.real   # shape (2, len(t))
def kappa(D, a):
    pre = np.sqrt(a*D/((1 + a)*(D - 1))); d = 4*D*(D - 1) - a
    if d > 0:
        mu = np.sqrt(a*d); E = (a/mu)*(np.arctan(a/mu) + np.arctan((2*(D - 1) - a)/mu))
    else:
        nu = np.sqrt(a*(a - 4*D*(D - 1))); E = a/(2*nu)*np.log(abs((a - nu)*(a - 2*(D - 1) + nu)/((a + nu)*(a - 2*(D - 1) - nu))))
    return pre*np.exp(-E)
def _mono_prefix(g, x0, t):
    X = g.flow(x0, t); r, m = X; dm = np.diff(m); dr = np.diff(r)
    j = np.argmax(np.abs(m - m[0]) > 1e-10); sgn = np.sign(m[j] - m[0])
    ok = (dm*sgn >= -1e-12) & (dr*sgn > -1e-12) & (np.abs(r[1:]) + np.abs(m[1:]) < 1e3)
    k = np.argmin(ok) if not ok.all() else len(ok)
    return k, r, m
def orbit_piece(g, x0, direction, tmax=60., n=30000):
    """Follow the orbit from x0=(r0,m0) in field-time direction (+1/-1) while r and m both move monotonically
    in the same direction (sep. play needs r increasing in m). Two passes: find the stopping time, then resample densely."""
    t = direction*np.r_[0, np.geomspace(1e-9, tmax, 20000)]
    k, r, m = _mono_prefix(g, x0, t)
    T = abs(t[min(k, len(t) - 1)])
    t2 = direction*np.unique(np.r_[0, np.geomspace(1e-10, T, n//3), np.linspace(0, T, n), T - np.geomspace(1e-12, T, n//3)])
    k2, r, m = _mono_prefix(g, x0, t2)
    r, m = r[:k2 + 1], m[:k2 + 1]
    o = np.argsort(m, kind="stable"); r, m = r[o], m[o]; kp = np.r_[True, np.diff(m) > 1e-15]; return r[kp], m[kp]
def gamma(g, end, n=40000):
    """Orbit through the Riley point (cFI*end, end), followed away from the end, as far as it stays monotone."""
    x0 = np.array([g.cFI*end, end])
    # pick the time direction in which m moves away from end (into the interval)
    for d in (+1, -1):
        X = g.flow(x0, d*1e-4)
        if (X[0, 0] - x0[0])*np.sign(end) < 0: return orbit_piece(g, x0, d, n=n)
    raise RuntimeError
def through(g, r0, z0, toward, n=40000):
    """Orbit through (r0, z0) followed in the direction where m moves toward `toward`."""
    x0 = np.array([r0, z0])
    for d in (+1, -1):
        X = g.flow(x0, d*1e-6)
        if (X[1, 0] - z0)*(toward - z0) > 0: return orbit_piece(g, x0, d, n=n)
    return None
def roots_r(g, z, Ut):
    """r with L(r,z,z)=Ut (lower, upper)."""
    B, C, a = g.B, g.C, g.a; A2 = 1 + a; A1 = -2*(B*z + a*(1 + C)*z); A0 = (B*z)**2 + a*((1 + C)*z)**2 - Ut
    d = A1*A1 - 4*A2*A0
    if d < 0: return None
    q = np.sqrt(d); return (-A1 - q)/(2*A2), (-A1 + q)/(2*A2)
def indiff_points(g, orb, rp, mp, zlo, zhi, ngrid=3000):
    """Types z in (zlo,zhi) on orbit orb=(r,m) indifferent between (r(z),z) and the pool (rp,mp)."""
    r, m = orb; sel = (m > zlo) & (m < zhi)
    if sel.sum() < 3: return []
    zz = np.linspace(max(zlo, m[sel].min()), min(zhi, m[sel].max()), ngrid)
    f = lambda z: g.L(np.interp(z, m, r), z, z) - g.L(rp, mp, z)
    v = f(zz); out = []
    for i in range(len(zz) - 1):
        if v[i] == 0: out.append(zz[i])
        elif v[i]*v[i + 1] < 0: out.append(brentq(f, zz[i], zz[i + 1], xtol=1e-14))
    return out
class Profile:
    """pieces: list of ('sep', z1, z2, (r_arr, m_arr)) or ('pool', z1, z2, rp, mp), ordered, covering [lo,hi]."""
    def __init__(s, g, lo, hi, pieces, name=''):
        s.g, s.lo, s.hi, s.pieces, s.name = g, lo, hi, pieces, name
    def play(s, zs):
        r = np.full_like(zs, np.nan); m = np.full_like(zs, np.nan)
        for p in s.pieces:
            if p[0] == 'sep':
                _, z1, z2, (ra, ma) = p; sel = (zs >= z1) & (zs <= z2) & np.isnan(r)
                r[sel] = np.interp(zs[sel], ma, ra); m[sel] = zs[sel]
            else:
                _, z1, z2, rp, mp = p; sel = (zs >= z1) & (zs <= z2); r[sel] = rp; m[sel] = mp
        return r, m
    def disc(s):
        return [p[1] for p in s.pieces[1:]]
    def grid(s, n=3001, nb=60):
        """Type grid. On separating pieces the grid points are exact orbit samples (chosen uniformly in arc length),
        so every on-path play is exact; pools use a uniform grid plus points packed at the ends."""
        Z, R, M = [], [], []
        tot = s.hi - s.lo
        for p in s.pieces:
            z1, z2 = p[1], p[2]; k = max(int(n*(z2 - z1)/tot), 20)
            if p[0] == 'sep':
                ra0, ma0 = p[3]; sel = (ma0 >= z1) & (ma0 <= z2); ra, ma = ra0[sel], ma0[sel]
                if len(ma) < 2: continue
                arc = np.r_[0, np.cumsum(np.abs(np.diff(ma)) + np.abs(np.diff(ra)))]
                idx = np.unique(np.r_[np.searchsorted(arc, np.linspace(0, arc[-1], 2*k)).clip(0, len(ma) - 1), 0, len(ma) - 1,
                                      np.arange(min(nb, len(ma))), np.arange(max(len(ma) - nb, 0), len(ma))])
                # add exact end plays by interpolation (ends are indifference/edge types)
                ze = np.r_[z1, z2]; re = np.interp(ze, ma0, ra0)
                Z.append(np.r_[ma[idx], ze]); R.append(np.r_[ra[idx], re]); M.append(np.r_[ma[idx], ze])
            else:
                _, z1, z2, rp, mp = p
                zz = np.unique(np.r_[np.linspace(z1, z2, k), z1 + np.geomspace(1e-9, 1e-2, nb), z2 - np.geomspace(1e-9, 1e-2, nb)])
                zz = zz[(zz >= z1) & (zz <= z2)]
                Z.append(zz); R.append(np.full_like(zz, rp)); M.append(np.full_like(zz, mp))
        Z, R, M = np.concatenate(Z), np.concatenate(R), np.concatenate(M)
        o = np.lexsort((R, Z)); return Z[o], R[o], M[o]
    def gaps(s):
        zs, r, m = s.grid(n=3001, nb=10); out = []
        for z in s.disc():
            i = np.searchsorted(zs, z); # left limit at zs[i-1]... use exact pieces
        # exact one-sided plays from pieces
        for k in range(len(s.pieces) - 1):
            p, q = s.pieces[k], s.pieces[k + 1]
            rl = p[3] if p[0] == 'pool' else np.interp(p[2], p[3][1], p[3][0])
            rr = q[3] if q[0] == 'pool' else np.interp(q[1], q[3][1], q[3][0])
            if rr > rl + 1e-12: out.append((rl, rr))
        return out
def onpath_ic(g, zs, r, m, chunk=1500):
    U = g.L(r, m, zs); best = np.full_like(zs, np.inf)
    for i in range(0, len(zs), chunk):
        zz = zs[i:i + chunk][:, None]; best[i:i + chunk] = np.min(g.L(r[None, :], m[None, :], zz), axis=1)
    return float(np.max(U - best)), U
def test_rates(P, k=12, nout=10):
    zs, r, m = P.grid(n=2001, nb=10); out = []
    f = np.r_[np.geomspace(1e-4, 0.5, k//2), 1 - np.geomspace(1e-4, 0.5, k//2)]
    for a_, b_ in P.gaps(): out += list(a_ + (b_ - a_)*f)
    lr, hr = np.nanmin(r), np.nanmax(r); g = P.g
    S = max(hr - lr, abs(g.cFI)*(P.hi - P.lo), g.B*(P.hi - P.lo))
    o = np.geomspace(1e-4, 3*S, nout); out += list(hr + o) + list(lr - o)
    return np.array(out)
def evaluate(P, n=3001, k=12, nout=10, crit='D1', tolic=1e-7, full=True, tolg=1e-9):
    g = P.g; zs, r, m = P.grid(n)
    viol, U = onpath_ic(g, zs, r, m)
    res = dict(name=P.name, ic=viol)
    if viol > tolic: res['status'] = 'IC-fail'; return res
    rates = test_rates(P, k, nout); one_fail = []; it_fail = []
    for x in rates:
        o1 = itlib.iterate(g.B, g.C, g.a, x, zs, U, P.lo, P.hi, crit=crit, maxround=1)
        if o1['minE'] > tolg: one_fail.append(float(x))
    res['one_round_fail'] = len(one_fail); res['nrates'] = len(rates)
    if one_fail and not full: res['status'] = 'D1-fail'; res['first_fail'] = one_fail[0]; return res
    for x in rates:
        o = itlib.iterate(g.B, g.C, g.a, x, zs, U, P.lo, P.hi, crit=crit)
        if o['minE'] > tolg: it_fail.append((float(x), o['M'], o['minE']))
    res['iter_fail'] = len(it_fail)
    res['status'] = ('D1-fail' if one_fail else ('iter-fail' if it_fail else 'survives'))
    if it_fail: res['iter_fail_ex'] = it_fail[0]
    return res
def band_check(P, n=6001):
    """On (kappa lo, kappa hi): min increments of r and P between consecutive grid types."""
    g = P.g; zs, r, m = P.grid(n); Pi = g.B*m - r
    sel = (zs > g.kappa*P.lo) & (zs < g.kappa*P.hi)
    z, rr, pp = zs[sel], r[sel], Pi[sel]
    dr = np.diff(rr); dp = np.diff(pp)
    i = np.argmin(dp)
    return dict(min_dP=float(dp.min()), at=float(z[i]), dr_there=float(dr[i]), min_dr=float(dr.min()),
                hike_lowers_P=int(((dr > 1e-12) & (dp < -1e-12)).sum()))
def jump_P(P):
    """Inflation change and rate change across each discontinuity, and whether it lies in the band."""
    g = P.g; out = []
    for k in range(len(P.pieces) - 1):
        p, q = P.pieces[k], P.pieces[k + 1]; z = q[1]
        if p[0] == 'pool': rl, ml = p[3], p[4]
        else: rl, ml = np.interp(z, p[3][1], p[3][0]), z
        if q[0] == 'pool': rr, mr = q[3], q[4]
        else: rr, mr = np.interp(z, q[3][1], q[3][0]), z
        out.append(dict(z=z, dr=rr - rl, dP=(g.B*mr - rr) - (g.B*ml - rl), inband=bool(g.kappa*P.lo < z < g.kappa*P.hi)))
    return out
