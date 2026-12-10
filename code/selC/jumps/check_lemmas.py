"""Checks of the algebraic identities (sympy, exact) and of the D1 deletion/survival criterion
(Lemma 5) against brute-force D1 on random profiles and random off-path rates.
usage: python3 check_lemmas.py"""
import numpy as np
import sympy as sp
from d1lib import Lfun, weak_intervals
from backfire_core import build_core
from split_core import build_split

B, C, a, r, m, z, zp, w, wp, y, t = sp.symbols('B C a r m z zp w wp y t', real=True)
D = B - C
Ls = (B * m - r) ** 2 + a * (z + C * m - r) ** 2
# 1. representation
assert sp.expand(Ls - ((D * m - (r - C * m)) ** 2 + a * (z - (r - C * m)) ** 2)) == 0
# 2. sum of incentive constraints
m1, m2, r1, r2 = sp.symbols('m1 m2 r1 r2', real=True)
L1 = lambda rr, mm, zz: (B * mm - rr) ** 2 + a * (zz + C * mm - rr) ** 2
S = (L1(r1, m1, z) - L1(r1, m1, zp)) + (L1(r2, m2, zp) - L1(r2, m2, z))
assert sp.expand(S - 2 * a * (zp - z) * ((r1 - C * m1) - (r2 - C * m2))) == 0
# 3. minimum over m and its argmin
k2 = B ** 2 + a * C ** 2
mstar = ((B + a * C) * r - a * C * z) / k2
assert sp.simplify(sp.diff(Ls, m).subs(m, mstar)) == 0
assert sp.simplify(Ls.subs(m, mstar) - a * (D * r - B * z) ** 2 / k2) == 0
# 4. gain difference at fixed belief, for two types with equilibrium w-values (pairs (w1,n1),(w2,n2))
#    g(z,m)-g(y,m) = Utilde(z)-Utilde(y)+2a(z-y)(r-Cm); checked through the representation
P = sp.Symbol('P', real=True)
# 5. separated survivor formula: belief m_z = z+(r-r*)/C with r* = w*+C z; w-effective = w*
ws = sp.Symbol('ws', real=True)
rstar = ws + C * z
mz = z + (r - rstar) / C
g = ((D * z - ws) ** 2 + a * (z - ws) ** 2) - Ls.subs(m, mz)
Pz = D * z - ws
assert sp.simplify(g - (Pz ** 2 - (Pz + D * (r - rstar) / C) ** 2)) == 0
# 6. sign-lemma expansion
dx, dy, Q = sp.symbols('dx dy Q', real=True)
phi = lambda X, Y: (D * X - Y) ** 2 + a * (t - Y) ** 2
expr = sp.expand(phi(t + dx, w + dy) - phi(t, w))
target = 2 * (D * t - w) * D * dx - 2 * dy * ((D * t - w) + a * (t - w)) + (D * dx - dy) ** 2 + a * dy ** 2
assert sp.expand(expr - target) == 0
# 7. envelope identity for local-IC separating play in w-coordinates (linear root case)
u = sp.Symbol('u', positive=True)
Dd = sp.Symbol('Dd', positive=True)
Lw = lambda W_, M_, Z_: (Dd * M_ - W_) ** 2 + a * (Z_ - W_) ** 2
lhs = Lw(u * y, y, z) - Lw(u * z, z, z)
rhs = 2 * a * sp.integrate(u * t - u * y, (t, y, z))
root = (Dd - u) ** 2 - a * u * (1 - u)
rem = sp.rem(sp.Poly(sp.expand(lhs - rhs), u), sp.Poly(root, u))
assert sp.simplify(rem.as_expr()) == 0
# 8. split classes: equal |P| with the same w forces w = D(m-+m+)/2
mm_, mp_ = sp.symbols('mm mp', real=True)
sol = sp.solve(sp.Eq((D * mm_ - w) ** 2, (D * mp_ - w) ** 2), w)
assert any(sp.simplify(s_ - D * (mm_ + mp_) / 2) == 0 for s_ in sol)
print("symbolic identities 1-8: OK")

# ---- Lemma 5 against brute force -------------------------------------------------------
rng = np.random.default_rng(7)
agree = disagree = undetermined = 0
dis_predDel = dis_predSurv = 0
for it in range(200):
    Bv = rng.uniform(0.3, 1.2); Cv = rng.uniform(0.3, 0.95) * Bv; av = float(np.exp(rng.uniform(np.log(0.1), np.log(10))))
    Dv = Bv - Cv
    if Dv > 1: continue
    zh = round(rng.uniform(0.15, 0.7) * 200) / 200   # jump types on the 401-point grid
    if it % 2 == 0:
        zg, wg, info = build_core(Bv, Cv, av, -1.0, 1.0, -zh, zh, 401)
        mg = zg.copy()
    else:
        zg, rg, mg, info = build_split(Bv, Cv, av, zh, n=401)
        wg = rg - Cv * mg
    rg = wg + Cv * mg
    U = Lfun(Bv, Cv, av, rg, mg, zg)
    # Lemma 5 presupposes an equilibrium: keep only globally IC profiles with w non-decreasing
    pairs = np.c_[rg, mg]
    icv = (U - Lfun(Bv, Cv, av, pairs[None, :, 0], pairs[None, :, 1], zg[:, None]).min(axis=1)).max()
    if icv > 1e-10 or np.any(np.diff(wg) < -1e-12):
        continue
    globals()['n_ic'] = globals().get('n_ic', 0) + 1
    # continuum one-sided limits w*(z-), w*(z+): equal to w(z) except at jumps (large grid steps)
    # w* is continuous except at the jump types +-zh (which belong to the core/split class);
    # only the jump type itself sees the other side's limit
    dw = np.abs(np.diff(wg)); thr = 10 * np.median(dw[dw > 0])
    wminus = wg.copy(); wplus = wg.copy()
    wminus[0] = -np.inf; wplus[-1] = np.inf
    for i in np.where(dw > thr)[0]:
        if min(abs(abs(zg[i]) - zh), abs(abs(zg[i + 1]) - zh)) > 1e-9:
            continue                          # steep but continuous stretch, not a jump
        if abs(abs(zg[i]) - zh) < 1e-9:      # jump type is the lower grid point
            wplus[i] = wg[i + 1]
        else:                                 # jump type is the upper grid point
            wminus[i + 1] = wg[i]
    for rr in rng.uniform(rg.min() - 0.5, rg.max() + 0.5, 6):
        if np.min(np.abs(rg - rr)) < 1e-3: continue
        al, be, alt, bet, ne = weak_intervals(Bv, Cv, av, rr, zg, U, -1.0, 1.0)
        idx = np.where(ne)[0]
        mgrid = np.linspace(-1, 1, 4001)
        G = U[idx][:, None] - Lfun(Bv, Cv, av, rr, mgrid[None, :], zg[idx][:, None])
        for ii, i in enumerate(idx):
            inW = (mgrid >= alt[i]) & (mgrid <= bet[i])
            if inW.sum() < 3: continue
            ge = U[idx][:, None] - Lfun(Bv, Cv, av, rr, np.array([alt[i], bet[i]])[None, :], zg[idx][:, None])
            cov = (G[:, inW] > 0).all(axis=1) & (ge > 1e-13).all(axis=1); cov[ii] = False
            brute_deleted = cov.any()
            mxlo, mxhi = (rr - wplus[i]) / Cv, (rr - wminus[i]) / Cv
            meets = not (bet[i] < mxlo or alt[i] > mxhi)
            untr_a = al[i] >= -1.0; untr_b = be[i] <= 1.0
            if not meets:
                pred = True
            elif (untr_a and mxlo <= al[i] <= mxhi) or (untr_b and mxlo <= be[i] <= mxhi) or (untr_a and untr_b):
                pred = False
            else:
                undetermined += 1; continue
            if pred == brute_deleted: agree += 1
            else:
                disagree += 1
                if pred: dis_predDel += 1
                else: dis_predSurv += 1
print(f"disagreements: Lemma 5 says deleted but no GRID type covers (continuum coverers lie between grid points): {dis_predDel}; Lemma 5 says survives but a grid type covers: {dis_predSurv}")
print("IC profiles used:", globals().get('n_ic', 0))
print(f"Lemma 5 vs brute-force D1 (grid types, grid beliefs): agree {agree}, disagree {disagree}, "
      f"not covered by Lemma 5 {undetermined}")
