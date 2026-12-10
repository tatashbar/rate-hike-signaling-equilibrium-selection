"""l4_b1_run: b1_run on l4_b1_core (CLOSE45.md).

Original docstring: b1_run <f>: certified enclosure of delta = S(Pihat) - Pihat for the continuous-model map S at the spline base
point Pihat (b1_core), at every prior p in [-Pbar, Pbar] (Pbar = 8/5, paper units), in the sup norm and in the
slope norm ||delta'||_inf.  Calibration B = (0.8, 0.5, 1), n = 5, q = q_N(f) (exact rational, as c_B_mn.py).

  (a) nodes p_k = k hp, k = 0..160, hp = 1/100: delta(p_k) enclosed (Pi_c by the exact towers; Pi_u by the
      invariant band on through-zero paths and by Lemma P on anchored paths; exact window integrals; exact
      f_z moments with the second-order step form)
  (b) cells [p_k, p_{k+1}]: delta'(p) enclosed for all p in the cell (Pi_c' centred; Pi_u' by the comoving
      through-zero bounds and the w = nu |Delta| comparison on anchored paths); the cell that contains the
      switch prior p_s is split into a through-zero box [p_k, ps_hi] and an anchored box [ps_lo, p_{k+1}]
  (c) delta(p) in delta(p_k) + (p - p_k) delta'(cell) on each cell; delta is odd, so p >= 0 suffices.
Writes b1_run_<f>.out and b1_run_<f>.json.
"""
import os, sys, time, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from fractions import Fraction as Fr
import l4_b1_core as C
from l4_b1_core import IA, _dn, _up, lamstar, Phi_pt, Phi_box, Phif

f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 160            # cells on [0, 8/5]
NM = int(sys.argv[3]) if len(sys.argv) > 3 else 2000           # uniform m steps on [-2, 2]
OUT = os.path.join(HERE, 'l4_b1_run_%s.out' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

T0 = time.time()
M = C.Model(f)
pr('b1_run  f=%s  q_N=%s (=%.17g; float q %.17g)  psi_hat=%s (=%.12g)  Pihat slopes in [%.12g, %.12g]' %
   (f, M.q, float(M.q), M.q_float, M.psi, float(M.psi), float(M.slope_min), float(M.slope_max)))
pr('  |h| <= %.3e on [-8/5, 8/5] (h = Pihat - psi_hat y); grid: %d cells in p, %d uniform m steps' % (M.hbound, NP, NM))
assert M.slope_min > 0                                       # Pihat' > 0: Delta decreasing in p
kappa = M.I_kappa; q = M.I_q; q1 = M.I_1q

# ------------------------------------------------------------------ m grid (ascending), refined at both edges
EPS = 1e-9
tg = EPS * 1.35 ** np.arange(0, 80); tg = tg[tg < 4.0 / NM]
mg = np.unique(np.concatenate([np.linspace(-2.0, 2.0, NM + 1), 2.0 - tg, -2.0 + tg]))
Ns = mg.size - 1
ma, mb = mg[:-1], mg[1:]
I0, I1, J1 = M.moments(ma, mb)
pr('  m grid: %d steps; first stretch eps = %.1e;  sum I0 in [%.15f, %.15f]' % (Ns, EPS, I0.sum(0).lo, I0.sum(0).hi))

# ------------------------------------------------------------------ switch prior
def dedge(p): return M.Delta_edge(np.array([p]), +1)
lo_, hi_ = 0.0, 1.6
assert dedge(0.0).lo[0] > 0
if dedge(1.6).hi[0] < 0:
    for _ in range(200):
        c_ = 0.5 * (lo_ + hi_)
        if float(dedge(c_).lo[0] + dedge(c_).hi[0]) > 0: lo_ = c_
        else: hi_ = c_
    ps_lo, ps_hi = lo_, hi_
    while not dedge(ps_lo).lo[0] > 0: ps_lo = np.nextafter(ps_lo, -1) - 1e-16
    while not dedge(ps_hi).hi[0] < 0: ps_hi = np.nextafter(ps_hi, 2) + 1e-16
else:
    ps_lo = ps_hi = None
pr('  switch prior p_s in [%.17g, %.17g] (Delta(p,2) > 0 below, < 0 above); Delta(0,-2) = %.6g < 0' %
   (ps_lo, ps_hi, M.Delta_edge(np.array([0.0]), -1).hi[0]))
assert M.Delta_edge(np.array([0.0]), -1).hi[0] < 0        # Delta(p,-2) < 0 for all p >= 0 (decreasing in p)

# ------------------------------------------------------------------ Delta at (p, m_j) for all needed p
pk = np.linspace(0.0, 1.6, NP + 1)
plist = np.unique(np.concatenate([pk, [ps_lo, ps_hi]]))
t1 = time.time()
DL = np.empty((plist.size, mg.size)); DH = np.empty((plist.size, mg.size))
inner = np.abs(mg) < 2.0
for i, p in enumerate(plist):
    d = M.Delta(np.full(inner.sum(), p), mg[inner]); DL[i, inner] = d.lo; DH[i, inner] = d.hi
    for e, jj in ((1, mg.size - 1), (-1, 0)):
        de = M.Delta_edge(np.array([p]), e); DL[i, jj] = de.lo[0]; DH[i, jj] = de.hi[0]
pidx = {float(p): i for i, p in enumerate(plist)}
pr('  Delta on %d x %d points in %.1fs; max width %.2e' % (plist.size, mg.size, time.time() - t1, (DH - DL).max()))
# monotonicity in m along the grid (1 - D > 0 is checked on boxes below; this is a consistency check)
assert np.all(DH[:, 1:] >= DL[:, :-1])

def Dl_(p): return DL[pidx[float(p)]]
def Dh_(p): return DH[pidx[float(p)]]

# ------------------------------------------------------------------ box fields for a p-box, all steps
def fields(Plo, Phi, cen=False):
    D, Dp, Ap, Dm = M.boxes(np.full(Ns, Plo), np.full(Ns, Phi), ma, mb, centred_Ap=cen)
    assert D.hi.max() < 1.0 and D.lo.min() > 0.5
    return D, Dp, Ap, Dm

def clip0(X): return IA(np.maximum(X.lo, 0.0), np.maximum(X.hi, 0.0))
def absmax(X): return np.maximum(np.abs(X.lo), np.abs(X.hi))
def pm(x): x = np.asarray(x, float); return IA(-x, x)
def cummax_from(v, start, end, step):
    out = v.copy(); acc = None
    for j in range(start, end, step):
        acc = v[j] if acc is None else max(acc, v[j]); out[j] = acc
    return out

# ------------------------------------------------------------------ through-zero box
def tz_box(Plo, Phi, deriv):
    D, Dp, Ap, Dm = fields(Plo, Phi, deriv)
    dLo, dHi = Dl_(Phi), Dh_(Plo)              # Delta(P.hi, .) lower; Delta(P.lo, .) upper
    smin = dLo[:-1]                             # min over box x step  (at P.hi, m_j)
    smax = dHi[1:]                              # max over box x step  (at P.lo, m_{j+1})
    up = smin > 0; dn = smax < 0; z0 = ~(up | dn)
    J0 = np.where(z0)[0]; assert J0.size > 0 and np.all(np.diff(J0) == 1)
    j0, j1 = J0[0], J0[-1]
    assert np.all(up[j1 + 1:]) and np.all(dn[:j0])
    # band: cumulative D range from the m0 region outward
    cl = D.lo.copy(); ch = D.hi.copy()
    dinit_lo = D.lo[j0:j1 + 1].min(); dinit_hi = D.hi[j0:j1 + 1].max()
    cl[j0:j1 + 1] = dinit_lo; ch[j0:j1 + 1] = dinit_hi
    a_l, a_h = dinit_lo, dinit_hi
    for j in range(j1 + 1, Ns): a_l = min(a_l, D.lo[j]); a_h = max(a_h, D.hi[j]); cl[j] = a_l; ch[j] = a_h
    a_l, a_h = dinit_lo, dinit_hi
    for j in range(j0 - 1, -1, -1): a_l = min(a_l, D.lo[j]); a_h = max(a_h, D.hi[j]); cl[j] = a_l; ch[j] = a_h
    Lam = lamstar(IA(cl, ch)); Dc = IA(cl, ch)
    om = 1.0 - D
    # int Delta f_z on each step
    d_left = IA(dLo[:-1], dHi[:-1]); d_right = IA(dLo[1:], dHi[1:])
    intU = d_left * I0 + om * I1
    intD = d_right * I0 - om * J1
    rngD = IA(smin, smax)
    intZ = rngD * I0
    lo_ = np.where(up, intU.lo, np.where(dn, intD.lo, intZ.lo)); hi_ = np.where(up, intU.hi, np.where(dn, intD.hi, intZ.hi))
    intDelta = IA(lo_, hi_)
    val = -(kappa * (Lam * intDelta).sum(0))
    if not deriv: return val, None, dict(J0=(j0, j1), lamw=float((Lam.hi - Lam.lo).max()), Lam=Lam)
    # derivative bounds (BOUND1.md, Section 3.2)
    absint = np.where(up, intU.hi, np.where(dn, -intD.lo, absmax(rngD) * I0.hi))
    x = Lam * 2.0 - 1.0
    assert x.lo.min() > 0
    r1 = x * (1.0 + x * x) / ((Dc + (1.0 - Dc) * x * x) * 2.0)
    PhB = Phi_box(Lam, D)
    mPl = D / (x * x) + om                                       # -Phi_lambda
    r2 = PhB / mPl
    Dtp = Dp + Dm * Ap / om                                     # D_p at fixed delta
    xi = Dtp * (r1 + r2 / om)
    Nnu = absmax(xi)
    PhD = (1.0 + x * x) / (x * 2.0)
    Dts = absmax(Dm / om)                                       # |dD/ds| along the branch
    smaxabs = np.maximum(np.abs(smin), np.abs(smax))
    bmin = mPl.lo + om.lo - smaxabs * Dts
    assert bmin.min() > 0
    xmu = absmax(PhD) * Dts / bmin
    # cumulative maxima from the m0 region outward
    def cum(v):
        out = v.copy(); init = v[j0:j1 + 1].max(); out[j0:j1 + 1] = init
        a = init
        for j in range(j1 + 1, Ns): a = max(a, v[j]); out[j] = a
        a = init
        for j in range(j0 - 1, -1, -1): a = max(a, v[j]); out[j] = a
        return out
    Nnu = cum(Nnu); Mmu = cum(xmu)
    # sharper: two-sided step comparison in s = |Delta| for nu~ and mu (BOUND1.md, Lemma 5), signed
    ximu = PhD * (Dm / om) / IA(bmin, (mPl + om + smaxabs * Dts).hi)
    amu = np.maximum(np.abs(ximu.lo), np.abs(ximu.hi))
    ximu = IA(np.where(dn, -ximu.hi, np.where(up, ximu.lo, -amu)), np.where(dn, -ximu.lo, np.where(up, ximu.hi, amu)))  # D~' = -D_m/(1-D) below m0; both signs on the m0 steps
    hs_lo = _dn(om.lo * _dn(mb - ma)); hs_hi = _up(om.hi * _up(mb - ma))
    def track(X, coef):
        rlo = X.lo.copy(); rhi = X.hi.copy()
        ilo = X.lo[j0:j1 + 1].min(); ihi = X.hi[j0:j1 + 1].max()
        rlo[j0:j1 + 1] = ilo; rhi[j0:j1 + 1] = ihi
        for rngj in (range(j1 + 1, Ns), range(j0 - 1, -1, -1)):
            wl, wh = ilo, ihi
            for j in rngj:
                sl_, sh_ = (smin[j], smax[j]) if up[j] else (-smax[j], -smin[j])
                al = _dn(coef.lo[j] / _up(sh_ * om.hi[j])); fac = _up(1.0 / _dn(1.0 + _dn(al * hs_lo[j])))
                ah = _up(coef.hi[j] / _dn(sl_ * om.lo[j])) if sl_ > 0 else np.inf
                gf = max(0.0, _dn(1.0 - _up(ah * hs_hi[j]))) if np.isfinite(ah) else 0.0
                xl, xh = X.lo[j], X.hi[j]
                wh_n = _up(xh + _up((wh - xh) * fac)) if wh >= xh else _up(xh - _dn((xh - wh) * gf))
                wl_n = _dn(xl - _up((xl - wl) * fac)) if wl <= xl else _dn(xl + _dn((wl - xl) * gf))
                rl = min(wl, xl) if wl < xl else min(wl, wl_n); rh = max(wh, xh) if wh > xh else max(wh, wh_n)
                rlo[j], rhi[j] = rl, rh; wl, wh = wl_n, wh_n
        return IA(rlo, rhi)
    NU = track(xi, mPl); MU = track(ximu, IA(bmin, (mPl + om + smaxabs * Dts).hi))
    NU = IA(np.maximum(NU.lo, -Nnu), np.minimum(NU.hi, Nnu)); MU = IA(np.maximum(MU.lo, -Mmu), np.minimum(MU.hi, Mmu))
    # T1 = int nu~ Delta f_z, T2 = int Phi Delta_p/(1-D) f_z = -int |Delta| mu A_p f_z (Phi = |Delta|(1-D) mu)
    absI = IA(np.where(up, intU.lo, np.where(dn, -intD.hi, 0.0)), absint)
    sgnI = IA(np.where(up, intU.lo, np.where(dn, intD.lo, -absint)), np.where(up, intU.hi, np.where(dn, intD.hi, absint)))
    T1 = NU * sgnI
    T2 = -(MU * Ap * absI)
    T3 = -(Lam * Ap * I0)
    der = -(kappa * (T1 + T2 + T3).sum(0))
    return val, der, dict(J0=(j0, j1), lamw=float((Lam.hi - Lam.lo).max()), T12=float(kappa.hi * max(abs(T1.sum(0).lo), abs(T1.sum(0).hi)) + kappa.hi * max(abs(T2.sum(0).lo), abs(T2.sum(0).hi))),
                          Nnu=float(Nnu.max()), Mmu=float(Mmu.max()))

# ------------------------------------------------------------------ anchored boxes (kind 'hi', anchor m = 2), vectorized over boxes
def iroot_upper(u0, hc, D, lo):
    a = np.array(lo, float).copy(); b = np.array(u0, float).copy()
    for _ in range(60):
        c = 0.5 * (a + b); fc = c - u0 - hc * Phif(c, D)
        a = np.where(fc < 0, c, a); b = np.where(fc < 0, b, c)
    v = np.minimum(_up(_up(b)), u0)
    fv = IA.c(v) - IA.c(u0) - IA.c(hc) * Phi_pt(IA.c(v), IA.c(D))
    return np.where(fv.lo >= 0, v, u0)
def iroot_lower(u0, hc, D, hi):
    a = np.array(u0, float).copy(); a = np.where(a <= 0.5, np.nextafter(0.5, 1) + 1e-15, a); b = np.array(hi, float)
    for _ in range(60):
        c = 0.5 * (a + b); fc = c - u0 - hc * Phif(c, D)
        a = np.where(fc < 0, c, a); b = np.where(fc < 0, b, c)
    v = np.maximum(_dn(_dn(a)), u0)
    vv = np.where(v <= 0.5, 0.75, v)
    fv = IA.c(vv) - IA.c(u0) - IA.c(hc) * Phi_pt(IA.c(vv), IA.c(D))
    return np.where((fv.hi <= 0) & (v > 0.5), v, u0)

def an_boxes(Plos, Phis, deriv, trace=None):
    """anchored at m = 2 (Delta < 0 on [-2,2]); boxes [Plo_b, Phi_b]; returns Pi_u and Pi_u' enclosures."""
    nb = len(Plos)
    FD = [fields(a, b, deriv) for a, b in zip(Plos, Phis)]
    Dlo = np.array([x[0].lo for x in FD]); Dhi = np.array([x[0].hi for x in FD])
    Dplo = np.array([x[1].lo for x in FD]); Dphi = np.array([x[1].hi for x in FD])
    Aplo = np.array([x[2].lo for x in FD]); Aphi = np.array([x[2].hi for x in FD])
    # A = -Delta: min over box x step at (P.lo, m_{j+1}), max at (P.hi, m_j)
    Amin = np.array([-Dh_(a)[1:] for a in Plos]); Amax = np.array([-Dl_(b)[:-1] for b in Phis])
    Atop_lo = np.array([-Dh_(a)[1:] for a in Plos]); Atop_hi = np.array([-Dl_(b)[1:] for b in Phis])
    assert np.all(Amax > 0)
    hl = _dn(mb - ma); hh = _up(mb - ma)
    L = np.full(nb, 0.5); U = np.full(nb, 0.5)
    rmax = np.full(nb, -np.inf)
    accV = IA(np.zeros(nb), np.zeros(nb)); accP = IA(np.zeros(nb), np.zeros(nb))
    wlo = np.zeros(nb); whi = np.zeros(nb)
    maxw = 0.0
    for j in range(Ns - 1, -1, -1):
        Dl, Dh = Dlo[:, j], Dhi[:, j]
        rmax = np.maximum(rmax, Dh)
        cap = lamstar(IA(rmax, rmax)).hi
        Amn = Amin[:, j]; Amx = Amax[:, j]
        cl = _dn(1.0 / _up(Amx)); ch = np.where(Amn > 0, _up(1.0 / np.where(Amn > 0, _dn(Amn), 1.0)), np.inf)
        if j == Ns - 1:
            # first stretch [2 - eps, 2]: lambda in [1/2, 1/2 + sqrt(eps/delta_min)] (BOUND1.md Lemma 3)
            dmin = _dn(Amin[:, j] - hh[j])                     # |Delta| >= |Delta(2)| - eps  (|dDelta/dm| <= 1)
            dmin = np.array([_dn(-Dh_(a)[-1]) for a in Plos]) - hh[j]
            Ue = np.where(dmin > 0, _up(0.5 + _up(np.sqrt(_up(hh[j] / np.where(dmin > 0, dmin, 1.0))))), cap)
            Ue = np.minimum(Ue, cap)
            lamlo = np.full(nb, 0.5); lamhi = Ue
            L = np.full(nb, 0.5); U = Ue
        else:
            lsH = lamstar(IA(Dh, Dh)); lsL = lamstar(IA(Dl, Dl))
            # upper comparison
            Us = np.maximum(U, np.nextafter(0.5, 1))
            with np.errstate(divide='ignore', invalid='ignore'):
                ph = Phi_pt(IA.c(Us), IA.c(Dh))
            inc = (ph.lo >= 0) | (U <= 0.5); dec = (ph.hi <= 0) & (U > 0.5)
            with np.errstate(invalid='ignore', over='ignore'):
                ue = np.where(np.isfinite(ch) & (U > 0.5), (IA.c(U) + IA.c(hh[j]) * IA.c(np.where(np.isfinite(ch), ch, 0.0)) * ph).hi, np.inf)
            Uc_inc = np.minimum(ue, lsH.hi)
            Uc_dec = iroot_upper(U, hl[j] * cl, Dh, lsH.lo)
            Uc = np.where(inc, Uc_inc, np.where(dec, Uc_dec, np.maximum(U, lsH.hi)))
            # lower comparison
            half = L <= 0.5
            with np.errstate(divide='ignore', invalid='ignore'):
                pl = Phi_pt(IA.c(np.where(half, 0.75, L)), IA.c(Dl))
            incL = half | (pl.lo >= 0); decL = (~half) & (pl.hi <= 0)
            with np.errstate(invalid='ignore', over='ignore'):
                le = np.where(np.isfinite(ch), (IA.c(np.where(half, 0.75, L)) + IA.c(hh[j]) * IA.c(np.where(np.isfinite(ch), ch, 0.0)) * pl).lo, -np.inf)
            Lc_dec = np.maximum(le, lsL.lo)
            Lc_inc = iroot_lower(L, hl[j] * cl, Dl, lsL.hi)
            Lc = np.where(incL, Lc_inc, np.where(decL, Lc_dec, np.minimum(L, lsL.lo)))
            lamlo = np.maximum(np.minimum(L, Lc), 0.5); lamhi = np.minimum(np.maximum(U, Uc), cap)
            L = np.maximum(Lc, 0.5); U = np.minimum(Uc, cap)
        maxw = max(maxw, float((lamhi - lamlo)[I0.hi[j] > 1e-6].max()) if np.any(I0.hi[j] > 1e-6) else 0.0)
        Lam = IA(lamlo, lamhi)
        if trace is not None: trace.append((j, lamlo.copy(), lamhi.copy()))
        Dbx = IA(Dl, Dh); om = 1.0 - Dbx
        Atop = clip0(IA(Atop_lo[:, j], Atop_hi[:, j]))
        intA = Atop * I0[j] + om * J1[j]
        accV = accV + Lam * intA
        if deriv:
            Ab = clip0(IA(Amn, Amx)); Ap = IA(Aplo[:, j], Aphi[:, j]); Dp = IA(Dplo[:, j], Dphi[:, j])
            x = Lam * 2.0 - 1.0; x = IA(np.maximum(x.lo, 0.0), x.hi)
            # phi = Phi x^2 / D with Phi from its monotone endpoint range (tighter than the natural form)
            phi_nat = x * (Dbx * (1.0 - x) - x * (1.0 + x) * om) / (Dbx * 2.0)
            if j == Ns - 1: phi = phi_nat
            else:
                ok = Lam.lo > 0.5 + 1e-12
                Ls = IA(np.where(ok, Lam.lo, 0.75), np.where(ok, Lam.hi, 0.75))
                phi_m = Phi_box(Ls, Dbx) * x * x / Dbx
                phi = IA(np.where(ok, np.maximum(phi_nat.lo, phi_m.lo), phi_nat.lo), np.where(ok, np.minimum(phi_nat.hi, phi_m.hi), phi_nat.hi))
            xi = -(Ap * phi) + Ab * Dp * (1.0 + x * x) * x / (Dbx * 2.0)
            if j == Ns - 1:
                nlo = np.minimum(0.0, xi.lo); nhi = np.maximum(0.0, xi.hi)
                rlo, rhi = nlo, nhi; wlo, whi = nlo, nhi
            else:
                # w' = -a (w - xi), a = D/(x^2 |Delta|) in [al, ah], xi in [xi.lo, xi.hi] on the step (t = 2 - m):
                #   away from xi: |w - xi| contracts at least like exp(-al h) <= 1/(1 + al h);
                #   towards xi:   it closes at most like exp(-ah h) >= 1 - ah h
                al = _dn(Dl / _up(_up(x.hi * x.hi) * Amx))
                with np.errstate(divide='ignore', over='ignore'):
                    ah = np.where((x.lo > 0) & (Amn > 0), _up(Dh / _dn(_dn(x.lo * x.lo) * np.where(Amn > 0, Amn, 1.0))), np.inf)
                fac = _up(1.0 / _dn(1.0 + _dn(al * hl[j])))
                with np.errstate(invalid='ignore', over='ignore'):
                    gfac = np.where(np.isfinite(ah), np.maximum(0.0, _dn(1.0 - _up(ah * hh[j]))), 0.0)
                rlo = np.minimum(wlo, xi.lo); rhi = np.maximum(whi, xi.hi)
                whi_n = np.where(whi >= xi.hi, _up(xi.hi + _up(_up(whi - xi.hi) * fac)), _up(xi.hi - _dn(_dn(xi.hi - whi) * gfac)))
                wlo_n = np.where(wlo <= xi.lo, _dn(xi.lo - _up(_up(xi.lo - wlo) * fac)), _dn(xi.lo + _dn(_dn(wlo - xi.lo) * gfac)))
                # the range on the step: between the start and end bounds when both lie on one side of xi
                rlo = np.where(wlo >= xi.lo, np.minimum(wlo, wlo_n), rlo); rhi = np.where(whi <= xi.hi, np.maximum(whi, whi_n), rhi)
                whi, wlo = whi_n, wlo_n
            Wr = IA(rlo, rhi)
            accP = accP + Wr * I0[j] + Lam * Ap * I0[j]
    val = kappa * accV
    der = kappa * accP if deriv else None
    return val, der, maxw

def main():
    global LOG
    # ------------------------------------------------------------------ nodes
    t1 = time.time()
    Pc_n = M.Pi_c(pk)
    Pih = M.PiI(IA(pk, pk))
    Pu_lo = np.empty(pk.size); Pu_hi = np.empty(pk.size); kinds = []
    an_idx = []
    lamw_tz = 0.0
    for k, p in enumerate(pk):
        if ps_lo is None or p < ps_lo:
            v, _, info = tz_box(p, p, False); Pu_lo[k] = v.lo; Pu_hi[k] = v.hi; kinds.append('tz'); lamw_tz = max(lamw_tz, info['lamw'])
        else:
            assert p > ps_hi; kinds.append('an'); an_idx.append(k)
    if an_idx:
        v, _, lamw_an = an_boxes([pk[k] for k in an_idx], [pk[k] for k in an_idx], False)
        Pu_lo[an_idx] = v.lo; Pu_hi[an_idx] = v.hi
    else: lamw_an = 0.0
    Pu_n = IA(Pu_lo, Pu_hi)
    S_n = q * Pc_n + q1 * Pu_n
    dn_ = S_n - Pih
    pr('\n(a) nodes: %d priors p_k = k/%d (k = 0..%d); %.1fs.  lambda band width (tz) <= %.2e, anchored Lemma P width <= %.2e (where f_z mass > 1e-6)' %
       (pk.size, NP // 1.6 if False else int(round(NP / 1.6)), NP, time.time() - t1, lamw_tz, lamw_an))
    pr('    max |delta(p_k)| <= %.4e ; max enclosure width %.2e ; |delta(0)| <= %.2e (oddness: delta(0) = 0)' %
       (absmax(dn_).max(), (dn_.hi - dn_.lo).max(), absmax(dn_)[0]))
    # float comparison with gapmodel (scaled units x 2)
    try:
        import gapmodel as GM
        G = GM.GapModel(0.8, 0.5, 1.0, M.q_float, 4, 1, Nh=41, Nm=801); Sf = 2 * G.S(M.vh, pk / 2)
        pr('    float check: max |mid S_enc - S_gapmodel| = %.2e (gapmodel quadrature/spline approximation of A^2)' % np.abs(S_n.mid - Sf).max())
    except Exception as ex:
        pr('    float check skipped:', ex)
    for k in range(0, pk.size, max(1, NP // 10)):
        pr('    p=%.2f %s  delta in [% .3e, % .3e]' % (pk[k], kinds[k], dn_.lo[k], dn_.hi[k]))

    # ------------------------------------------------------------------ cells
    t1 = time.time()
    cells = []
    for k in range(NP):
        a, b = pk[k], pk[k + 1]
        if ps_lo is not None and a < ps_hi and b > ps_lo:
            cells.append((a, ps_hi, 'tz', k)); cells.append((ps_lo, b, 'an', k))
        elif ps_lo is None or b <= ps_lo: cells.append((a, b, 'tz', k))
        else: cells.append((a, b, 'an', k))
    dlo = np.empty(len(cells)); dhi = np.empty(len(cells)); extra = {}
    tzinfo = []
    for i, (a, b, kd, k) in enumerate(cells):
        if kd == 'tz':
            _, der, info = tz_box(a, b, True); tzinfo.append(info)
            dlo[i], dhi[i] = der.lo[0] if np.ndim(der.lo) else der.lo, der.hi[0] if np.ndim(der.hi) else der.hi
    ai = [i for i, c in enumerate(cells) if c[2] == 'an']
    if ai:
        _, der, _ = an_boxes([cells[i][0] for i in ai], [cells[i][1] for i in ai], True)
        dlo[ai] = der.lo; dhi[ai] = der.hi
    Pu1 = IA(dlo, dhi)
    Pc1 = IA(np.empty(len(cells)), np.empty(len(cells)))
    P1 = IA(np.empty(len(cells)), np.empty(len(cells)))
    for i, (a, b, kd, k) in enumerate(cells):
        v = M.Pi_c_prime(np.array([a]), np.array([b])); Pc1.lo[i] = v.lo[0]; Pc1.hi[i] = v.hi[0]
        v = M.I_psi + M.h1I.range(np.array([a]), np.array([b])); P1.lo[i] = v.lo[0]; P1.hi[i] = v.hi[0]
    d1 = q * Pc1 + q1 * Pu1 - P1
    pr('\n(b) cells: %d boxes (%d through-zero, %d anchored); %.1fs' % (len(cells), len(cells) - len(ai), len(ai), time.time() - t1))
    pr('    Pi_u\' widths: max %.2e (tz), %.2e (anchored);  Pi_c\' width max %.2e' %
       (max([(Pu1.hi[i] - Pu1.lo[i]) for i, c in enumerate(cells) if c[2] == 'tz'] + [0]),
        max([(Pu1.hi[i] - Pu1.lo[i]) for i in ai] + [0]), (Pc1.hi - Pc1.lo).max()))
    if tzinfo:
        pr('    tz derivative side terms: max kappa(T1+T2) bound %.2e; max N_nu %.2e; max M_mu %.2e' %
           (max(x['T12'] for x in tzinfo), max(x['Nnu'] for x in tzinfo), max(x['Mmu'] for x in tzinfo)))
    slope = absmax(d1).max()
    pr('    SLOPE NORM: ||delta\'||_inf <= %.4e  (= %.3e psi*,  psi* = %.6f)' % (slope, slope / 0.0505050505, 0.0505050505))
    worst = np.argsort(-absmax(d1))[:5]
    for i in worst:
        pr('      cell [%.4f, %.4f] %s: delta\' in [% .3e, % .3e]' % (cells[i][0], cells[i][1], cells[i][2], d1.lo[i], d1.hi[i]))

    # ------------------------------------------------------------------ (c) sup norm
    sup = 0.0
    for i, (a, b, kd, k) in enumerate(cells):
        if kd == 'tz' and (ps_lo is None or b <= ps_hi) and not (a < ps_hi and b >= ps_hi and False):
            base = IA(np.array(dn_.lo[k]), np.array(dn_.hi[k])); length = b - a
            if ps_lo is not None and b == ps_hi: length = ps_hi - a
            e = base + IA(np.array(0.0), np.array(_up(length))) * IA(np.array(d1.lo[i]), np.array(d1.hi[i]))
        else:
            base = IA(np.array(dn_.lo[k + 1]), np.array(dn_.hi[k + 1])); length = pk[k + 1] - a
            e = base - IA(np.array(0.0), np.array(_up(length))) * IA(np.array(d1.lo[i]), np.array(d1.hi[i]))
        sup = max(sup, float(max(abs(e.lo), abs(e.hi))))
    pr('\n(c) SUP NORM: sup_{|p| <= 8/5} |delta(p)| <= %.4e   (nodes alone: %.4e)' % (sup, absmax(dn_).max()))
    pr('    in scaled units (RESULT.md, z in [-1,1]): sup |delta| <= %.4e; slope norm unchanged' % (sup / 2))
    pr('\nruntime %.1fs' % (time.time() - T0))
    open(OUT, 'w').write('\n'.join(LOG) + '\n')
    json.dump(dict(f=f, q=str(M.q), psi=str(M.psi), sup=sup, slope=float(slope), ps=[ps_lo, ps_hi],
                   node_max=float(absmax(dn_).max()), cells=[[c[0], c[1], c[2], float(d1.lo[i]), float(d1.hi[i])] for i, c in enumerate(cells)],
                   nodes=[[float(p), float(dn_.lo[k]), float(dn_.hi[k])] for k, p in enumerate(pk)]),
              open(os.path.join(HERE, 'l4_b1_run_%s.json' % f), 'w'), indent=0)


if __name__ == '__main__':
    main()
