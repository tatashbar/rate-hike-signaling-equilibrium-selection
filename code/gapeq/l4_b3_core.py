"""l4_b3_core: b3_core with rigorous elementary functions (CLOSE45.md, S4).  Identical to b3_core.py except:
  * it imports l4_b2_core (rigorous iexp/ilog/ilog1p/iexpm1, pow-free fhat_float) instead of b2_core;
  * expu, and the path-envelope arguments slo/shi of anchored_cell, use the outward enclosures of l4_rig
    (no libm call, no EPS_F margin);
  * squares in fhat_up_on_loc are explicit products;
  * the envelope arguments use c+ rounded down and c- rounded up (one-ulp direction fix, see CLOSE45.md).
Remaining numpy/math transcendental calls (np.expm1 for the y-grid, math.log1p for its extent, math.log10 for
its size) only choose grid points; every bound is computed at the grid points that result.

Original docstring of b3_core: rigorous building blocks for BOUND3 (item 3 of CERT.md Section 4).

Scaled units (z in [-1,1], Pbar = 0.8), as b2_core.  Interval arithmetic, outward rounding and the
libm accuracy assumption are those of b2_core.

What is here
  * CalibD: the constants of a *constant* field D (any rational D in (s,1)): R = lambda*(D), r2, gamma, ...
    (copied from b2_core.Calib, but with D given), so that b2_core.Profile builds the anchored profile
    Lambda_D(sigma) with sigma = (1-D) tau.
  * Envelope: two profile tables at D- and D+ and rigorous lower / upper envelopes of the anchored path
    for every base field with Dl in [D-, D+] (comparison principle, BOUND3 Lemma 2).
  * anchored_cell(A0a, A0b, ...): certified upper bounds, uniform over every base whose anchor value
    A0 = |Delta(edge)| lies in [A0a, A0b] and whose fields satisfy Dl in [D-, D+], of
        TV0 = ||T||,   TV1 = sup ||DT[H]||,   TV2 = sup ||D^2T[H1,H2]||
    (total-variation norms of the kernel measure of BOUND3 Section 2 and of its first two variations),
    over directions with |H| <= a, |H'| <= b.  This is BOUND3 Proposition 4.

All notation follows BOUND3.md Sections 2-4.
"""
import math
import numpy as np
import mpmath as mp
from fractions import Fraction as Fr
from l4_b2_core import (I, Calib, Profile, dn, up, iexp, ilog, ilog1p, EPS_F, TINY, from_mp, from_fr,
                     fhat_up_on, fhat_lo_on, FHMAX, S_, RHO, BETA, KAPPA, SIGMA, PBAR, PSI, QN)


# --------------------------------------------------------------------------- scalar outward helpers
import l4_rig as RIG


def u_(x):
    return math.nextafter(x, math.inf)


def d_(x):
    return math.nextafter(x, -math.inf)


def expu(x):
    """upper bound of exp(x), x a float (already an upper bound of the argument)."""
    return RIG.exp_hi(x)


def mu(*a):
    """upper bound of a product of nonnegative floats / arrays."""
    r = np.asarray(a[0], float)
    for b in a[1:]:
        r = up(r * b)
    return r


def ad(*a):
    """upper bound of a sum of nonnegative floats / arrays."""
    r = np.asarray(a[0], float)
    for b in a[1:]:
        r = up(r + b)
    return r


def dv(a, b):
    """upper bound of a / b (a >= 0, b > 0 a lower bound)."""
    return up(np.asarray(a, float) / b)


def dvl(a, b):
    """lower bound of a / b (a >= 0 lower bound, b > 0 upper bound)."""
    return np.maximum(dn(np.asarray(a, float) / b), 0.0)


def ml(*a):
    r = np.asarray(a[0], float)
    for b in a[1:]:
        r = np.maximum(dn(r * b), 0.0)
    return r


# --------------------------------------------------------------------------- edge-localized density bound
# fhat(y) = f_z(1 - y), f_z the density of the mean of 5 U(-1,1): for 0 <= y <= 2/5 exactly
# fhat(y) = (5/2)^5 y^4 / 24 = y^4 / (24 (2/5)^5)  (only the top polynomial piece of the Irwin-Hall density enters),
# and fhat(2 - y) = fhat(y).  fhat_up_on adds an absolute error FH_ERR = 1e-11, which would destroy the y^4
# localization near the anchor when A0 is tiny; we use the exact polynomial there.
C4 = float(from_fr(Fr(5, 2) ** 5 / 24).hi) * (1 + 1e-15)


def fhat_up_on_loc(zlo, zhi):
    zlo = np.asarray(zlo, float); zhi = np.asarray(zhi, float)
    v = fhat_up_on(zlo, zhi)
    top = zhi <= 0.4
    bot = zlo >= 1.6
    z2 = up(zhi * zhi)
    vt = up(C4 * up(z2 * z2) * (1 + 1e-15))
    d2 = up(2.0 - zlo)
    d22 = up(d2 * d2)
    vb = up(C4 * up(d22 * d22) * (1 + 1e-15))
    return np.where(top, np.minimum(v, vt), np.where(bot, np.minimum(v, vb), v))


# --------------------------------------------------------------------------- constant-D calibration
class CalibD(Calib):
    """Calib with a given rational D (only the profile constants are set)."""

    def __init__(self, Dfr):
        self.Dfr = Dfr
        iv = mp.iv
        Dm = iv.mpf(Dfr.numerator) / Dfr.denominator
        sq = iv.sqrt(1 + 4 * Dm - 4 * Dm * Dm)
        Rm = ((1 - 2 * Dm) + sq) / (4 * (1 - Dm))
        r2m = ((1 - 2 * Dm) - sq) / (4 * (1 - Dm))
        xRm = 2 * Rm - 1
        gam = 2 * (Rm - r2m) / xRm
        PhiDR = Rm + (1 - Rm) / xRm
        self.mp = dict(D=Dm, R=Rm, r2=r2m, xR=xRm, gam=gam, PhiDR=PhiDR)
        self.D = from_mp(Dm); self.R = from_mp(Rm); self.r2 = from_mp(r2m)
        self.xR = from_mp(xRm); self.halfR = from_mp(Rm - iv.mpf(1) / 2)
        self.half_r2 = from_mp(iv.mpf(1) / 2 - r2m)
        self.Rr2 = from_mp(Rm - r2m)
        self.al1 = from_mp(xRm / (Rm - r2m)); self.al2 = from_mp((2 * r2m - 1) / (Rm - r2m))
        self.one_m2r2 = from_mp(1 - 2 * r2m)
        self.Kafr = Dfr / (1 - Dfr)
        self.Ka = from_fr(self.Kafr)
        self.gam = from_mp(gam); self.gm1 = from_mp(gam - 1); self.gm2 = from_mp(gam - 2)
        self.PhiDR = from_mp(PhiDR); self.cR = from_mp(PhiDR - Rm)


def lam_star(Dfr):
    """interval lambda*(D) for a rational D."""
    return CalibD(Dfr).R


# --------------------------------------------------------------------------- the ball and its fields
class Ball:
    """Fields of every Pi in the slope-norm ball ||Pi - Pi_L||_X <= rb (rb a Fraction), at calibration B.

    Dl in [Dm, Dp] = D_L -+ (beta/kappa) rho s rb       (RESULT Lemma 2(c))
    |Delta_p - Delta_{L,p}| <= (beta/kappa) rho (|p| + ebar) rb  <= (beta/kappa) Pbar rb
    """

    def __init__(self, f, rb):
        self.f = f; self.rb = rb
        self.CL = Calib(f)
        DL = self.CL.Dfr
        dD = BETA / KAPPA * RHO * S_ * rb
        self.DLfr = DL; self.Dmfr = DL - dD; self.Dpfr = DL + dD
        self.cm = float(from_fr(1 - self.Dpfr).lo)       # lower bound of A' = 1 - Dl
        self.cp = float(from_fr(1 - self.Dmfr).hi)       # upper bound of A'
        self.Dm = float(from_fr(self.Dmfr).lo); self.Dp = float(from_fr(self.Dpfr).hi)
        self.dDelta = float(from_fr(BETA / KAPPA * PBAR * rb).hi)
        # directions: |G_h| <= a, |G_h'| <= b for ||h'|| <= 1 (scaled units, rho (Pbar + ebar) = Pbar)
        self.a = float(from_fr(BETA / KAPPA * PBAR).hi)
        self.b = float(from_fr(BETA / KAPPA * S_ * RHO).hi)
        self.Cm = CalibD(self.Dmfr); self.Cp = CalibD(self.Dpfr)
        self.lsm = self.Cm.R; self.lsp = self.Cp.R           # band [lambda*(D-), lambda*(D+)]


class Envelope:
    """Rigorous envelopes of the anchored path for Dl in [D-, D+] (BOUND3 Lemma 2).

    lower: lambda(y) >= Lambda_{D-}(sigma_lo(y)), sigma_lo = ln(1 + c+ y / A0b)
    upper: lambda(y) <= Lambda_{D+}(sigma_hi(y)), sigma_hi = ln(1 + c- y / A0a)
    Lambda_D is the universal profile of the constant field D, in sigma_D = (1 - D) tau.
    """

    def __init__(self, B, SC=1.0, s_geo0=1e-12, ngeo=700):
        self.B = B
        self.s_first = 100.0 * s_geo0 * SC      # first node of the path grid: well above the table's first node
        self.Pm = Profile(B.Cm, s_end=4.5 * SC, h=1e-3 * SC, s_geo0=s_geo0 * SC, ngeo=ngeo, s_geo1=6e-3 * SC)
        self.Pp = Profile(B.Cp, s_end=4.5 * SC, h=1e-3 * SC, s_geo0=s_geo0 * SC, ngeo=ngeo, s_geo1=6e-3 * SC)
        self.Rp = float(B.Cp.R.hi)

    def lam_lo(self, s_lo):
        """lower bound of Lambda_{D-}(sigma) for sigma >= s_lo (array)."""
        P = self.Pm
        k = np.searchsorted(P.shi, s_lo, side='right') - 1      # largest k with shi[k] <= s_lo
        k = np.clip(k, 0, P.N)
        return np.where(s_lo <= 0, 0.5, P.l.lo[k])

    def lam_hi(self, s_hi):
        """upper bound of Lambda_{D+}(sigma) for sigma <= s_hi (array)."""
        P = self.Pp
        k = np.searchsorted(P.slo, s_hi, side='left')           # smallest k with slo[k] >= s_hi
        out = np.where(k <= P.N, P.l.hi[np.clip(k, 0, P.N)], self.Rp)
        return np.minimum(out, self.Rp)


# --------------------------------------------------------------------------- the anchored engine
def s_grid(SC, s_max, s_first=None):
    s_first = 1e-10 * SC if s_first is None else s_first
    ng = int(600 + 40 * max(0.0, math.log10(1e-10 * SC / s_first)))
    g = np.concatenate([[0.0], np.geomspace(s_first, 6e-3 * SC, ng),
                        np.arange(6e-3 * SC + 1e-3 * SC, 4.5 * SC, 1e-3 * SC)])
    if s_max > g[-1]:
        g = np.concatenate([g, np.arange(g[-1] + 1e-2 * SC, s_max + 1e-2 * SC, 1e-2 * SC)])
    return g


def anchored_cell(B, E, A0a, A0b, SC=1.0, detail=False):
    """Certified (TV0, TV1, TV2) for anchored paths with anchor value A0 in [A0a, A0b] (A0a > 0).

    Cells in y = (A0a / cL)(e^s - 1), cL = 1 - D_L, up to y = 2.
    """
    a, b = B.a, B.b
    cm, cp, Dm, Dp = B.cm, B.cp, B.Dm, B.Dp
    cL = float(from_fr(1 - B.DLfr).mid())
    s_max = math.log1p(2.0 * cL / A0a) + 1e-9
    sg = s_grid(SC, s_max, getattr(E, 's_first', None))
    y = (A0a / cL) * np.expm1(sg)
    y[0] = 0.0
    y = y[y < 2.0]
    y = np.concatenate([y, [2.0]])
    n = len(y) - 1
    ya, yb = y[:-1], y[1:]
    w = up(yb - ya)                      # widths (upper)
    wl = np.maximum(dn(yb - ya), 0.0)    # widths (lower)
    # anchor value envelope A(y) in [A0a + c- y, A0b + c+ y]
    Alo = dn(A0a + dn(cm * ya)); Ahi = up(A0b + up(cp * yb))
    # path envelopes (sigma_lo at the cell start, sigma_hi at the cell end)
    # sigma_lo = ln(1 + c+ y/A0b) needs c+ = 1 - D- rounded DOWN, sigma_hi = ln(1 + c- y/A0a) needs c- = 1 - D+
    # rounded UP (envelope arguments; b3_core used the opposite one-ulp roundings, covered there by EPS_F)
    c_plo = float(from_fr(1 - B.Dmfr).lo); c_mhi = float(from_fr(1 - B.Dpfr).hi)
    slo = RIG.log1p_lo(dn(dn(c_plo * ya) / A0b))
    shi = RIG.log1p_hi(up(up(c_mhi * yb) / A0a))
    llo = E.lam_lo(slo); lhi = E.lam_hi(shi)
    lhi = np.maximum(lhi, llo)
    xlo = np.maximum(dn(2 * llo - 1), 0.0); xhi = up(2 * lhi - 1)
    flo = fhat_lo_on(ya, yb); fhi = fhat_up_on_loc(ya, yb)
    # functions of lambda (monotone): Phi_D = l + (1-l)/x decreasing; Phi = Dl Phi_D - l
    with np.errstate(divide='ignore', invalid='ignore'):
        PhiD_hi = up(llo + dv(1 - llo, xlo))                    # at lambda_lo
        PhiD_lo = dn(lhi + dvl(dn(1 - lhi), xhi))
        Phi_hi = up(up(Dp * PhiD_hi) - llo)
        Phi_lo = dn(dn(Dm * PhiD_lo) - lhi)
        absPhi = np.maximum(np.abs(Phi_hi), np.abs(Phi_lo))
        xPhiD = np.minimum(1.0, mu(xhi, PhiD_hi))              # x Phi_D <= 1 always
        xPhi = np.minimum(2.0, mu(xhi, absPhi))                # x |Phi| <= Dl + x <= 2
        iA = 1.0 / Alo; iA = up(iA)
        ix = up(1.0 / xlo)
        absPl = ad(mu(Dp, ix, ix), cp)                         # |Phi_lambda| <= D/x^2 + (1 - D)
        Pll = mu(4.0 * Dp, ix, ix, ix)                         # Phi_lambda_lambda = 4D/x^3
        PlD = mu(ix, ix)                                       # |Phi_lambdaD| = 1/x^2 - 1 <= 1/x^2
    # decay: int_cell ctilde/(x A) >= wl (1/(xhi Ahi) + c-/Ahi)
    Clo = ml(wl, ad(dvl(1.0, mu(xhi, Ahi)), dvl(cm, Ahi)))
    edec = np.minimum(1.0, expu(-Clo))
    # ----- first cell constants (cell 0): x^2 >= kap2 y on [0, y1]
    y1 = float(y[1])
    # x^2 >= 8 m sigma_{D-} while Lambda_{D-} <= l* = lhi[0] (BOUND2 Lemma 1(b)), m = min_{[1/2,l*]}(R-u)(u-r2),
    # and sigma_lo(y) = ln(1 + c+ y/A0b) >= c+ y/(A0b + c+ y1) on [0, y1]:  x^2 >= kap2 y there.
    Cm = B.Cm; ls = I(float(lhi[0]))
    mstar = min(float(((Cm.R - ls) * (ls - Cm.r2)).lo), float((Cm.halfR * Cm.half_r2).lo))
    assert mstar > 0 and lhi[0] < float(Cm.R.lo)
    kap2 = dn(8.0 * mstar * cp / up(A0b + up(cp * y1)) * (1 - 1e-15))
    sqi = up(2.0 * math.sqrt(up(y1 / kap2)) * (1 + 1e-15))   # int_0^y1 dy / x
    A0 = A0a
    # ---------------- forward recursions: N1 (|mu| x A), M1 (sup |mu| on cell), J1, N12, M12, J12
    M1 = np.zeros(n); M12 = np.zeros(n); E1 = np.zeros(n); E12 = np.zeros(n)
    S1 = ad(mu(xPhiD, b), mu(xPhi, a, iA))                  # sup x A |s|
    # cell 0
    m1h = dv(ad(b, dv(2 * a, A0)), mu(kap2, A0))           # sup |mu|/x on cell 0
    K12 = ad(mu(4 * Dp, m1h, m1h), mu(2.0, m1h, b),
             dv(mu(2 * a, ad(mu(Dp + cp, m1h), 1.5 * b)), A0), dv(mu(4.0, a, a), mu(A0, A0)))
    m12h = dv(K12, mu(kap2, A0))
    J1c0 = ad(mu(ad(mu(2.0, m1h), dv(a, A0)), sqi, 1.0 / A0 * (1 + 1e-15)),
              mu(ad(b, dv(mu(cp, a), A0)), y1, 1.0 / A0 * (1 + 1e-15)))
    J12c0 = ad(mu(ad(mu(2.0, m12h), mu(8.0, m1h, m1h), dv(mu(4.0, m1h, a), A0), dv(mu(2.0, a, a), mu(A0, A0))),
                  sqi, 1.0 / A0 * (1 + 1e-15)),
               mu(ad(mu(2.0, a, b), dv(mu(2.0 * cp, a, a), A0)), y1, 1.0 / (A0 * A0) * (1 + 1e-14)))
    Nn = mu(y1, ad(b, dv(2 * a, A0)))                      # N at node 1
    N12n = mu(y1, K12)
    for j in range(1, n):
        Nc = u_(Nn + float(mu(w[j], S1[j])))
        M1[j] = float(dv(Nc, mu(xlo[j], Alo[j])))
        m = M1[j]
        S12 = float(ad(mu(xhi[j], ad(mu(Pll[j], m, m), mu(2.0, PlD[j], m, b))),
                       mu(2.0, xhi[j], ad(mu(absPl[j], m), mu(PhiD_hi[j], b)), a, iA[j]),
                       mu(2.0, xPhi[j], a, a, iA[j], iA[j])))
        N12c = u_(N12n + float(mu(w[j], S12)))
        M12[j] = float(dv(N12c, mu(xlo[j], Alo[j])))
        m12 = M12[j]
        E1[j] = float(ad(mu(2.0, m, ix[j], ix[j], iA[j]), mu(a, ix[j], iA[j], iA[j]), mu(b, iA[j]),
                         mu(cp, a, iA[j], iA[j])))
        E12[j] = float(ad(mu(2.0, m12, ix[j], ix[j], iA[j]), mu(8.0, m, m, ix[j], ix[j], ix[j], iA[j]),
                          mu(4.0, m, a, ix[j], ix[j], iA[j], iA[j]), mu(2.0, a, a, ix[j], iA[j], iA[j], iA[j]),
                          mu(2.0, a, b, iA[j], iA[j]), mu(2.0 * cp, a, a, iA[j], iA[j], iA[j])))
        Nn = u_(float(mu(edec[j], Nn)) + float(mu(w[j], S1[j])))
        N12n = u_(float(mu(edec[j], N12n)) + float(mu(w[j], S12)))
    dJ = mu(w, E1); dJ12 = mu(w, E12)
    dJ[0] = J1c0; dJ12[0] = J12c0
    # ---------------- backward recursions: V, U, W at nodes, and the cell sups Vb, Ub, Wb
    phi = dv(fhi, xlo)                                     # f / x (cell 0: handled with sqi)
    psi1 = mu(2.0, M1, ix); psi12 = ad(mu(2.0, M12, ix), mu(4.0, M1, M1, ix, ix))
    cV = mu(w, phi); cU = mu(w, phi, ad(dJ, psi1))
    cW = mu(w, phi, ad(mu(ad(dJ, psi1), ad(dJ, psi1)), dJ12, psi12))
    # cell 0: int_0^y1 f/x <= fhi sqi;  psi1 <= 2 m1h, psi12 <= 2 m12h + 4 m1h^2 there
    p10 = 2 * m1h; p120 = float(ad(2 * m12h, mu(4.0, m1h, m1h)))
    cV[0] = float(mu(fhi[0], sqi)); cU[0] = float(mu(fhi[0], sqi, ad(dJ[0], p10)))
    cW[0] = float(mu(fhi[0], sqi, ad(mu(ad(dJ[0], p10), ad(dJ[0], p10)), dJ12[0], p120)))
    V = np.zeros(n + 1); U = np.zeros(n + 1); W = np.zeros(n + 1)
    Vb = np.zeros(n); Ub = np.zeros(n); Wb = np.zeros(n)
    for j in range(n - 1, -1, -1):
        dj = float(dJ[j]); dj12 = float(dJ12[j])
        tV = V[j + 1]; tU = u_(U[j + 1] + u_(dj * tV))
        tW = u_(u_(W[j + 1] + u_(2 * dj * U[j + 1])) + u_(u_(u_(dj * dj) + dj12) * tV))
        Vb[j] = u_(cV[j] + tV); Ub[j] = u_(cU[j] + tU); Wb[j] = u_(cW[j] + tW)
        e = float(edec[j]) if j > 0 else 1.0
        V[j] = u_(cV[j] + u_(e * tV)); U[j] = u_(cU[j] + u_(e * tU)); W[j] = u_(cW[j] + u_(e * tW))
    # ---------------- kernel bounds
    g = mu(lhi, ix, iA)
    G1 = ad(dv(M1, llo), mu(2.0, M1, ix), mu(a, iA))
    k0 = ad(mu(g, Vb), mu(up(1 - llo), phi))
    k1 = ad(mu(g, G1, Vb), mu(g, Ub), mu(M1, phi, ix))
    G2 = ad(mu(G1, G1), dv(M12, llo), mu(2.0, M12, ix), dv(mu(M1, M1), mu(llo, llo)), mu(4.0, M1, M1, ix, ix),
            mu(a, a, iA, iA))
    k2 = ad(mu(g, G2, Vb), mu(2.0, g, G1, Ub), mu(g, Wb), mu(M12, phi, ix), mu(4.0, M1, M1, phi, ix, ix))
    # cell 0 (y in [0, y1]): g <= 1/(x A0), so int g ... <= (...) sqi / A0
    G10 = float(ad(mu(4.0, m1h), dv(a, A0)))
    G20 = float(ad(mu(G10, G10), mu(4.0, m12h), mu(8.0, m1h, m1h), dv(mu(a, a), mu(A0, A0))))
    i0 = float(dv(sqi, A0))
    T0c = float(ad(mu(Vb[0], i0), mu(0.5, fhi[0], sqi)))
    T1c = float(ad(mu(ad(mu(G10, Vb[0]), Ub[0]), i0), mu(m1h, fhi[0], sqi)))
    T2c = float(ad(mu(ad(mu(G20, Vb[0]), mu(2.0, G10, Ub[0]), Wb[0]), i0),
                   mu(ad(m12h, mu(4.0, m1h, m1h)), fhi[0], sqi)))
    TV0 = u_(u_(0.5 * V[0]) + u_(T0c + float(np.sum(mu(w[1:], k0[1:])) * (1 + 1e-12))))
    TV1 = u_(u_(0.5 * U[0]) + u_(T1c + float(np.sum(mu(w[1:], k1[1:])) * (1 + 1e-12))))
    TV2 = u_(u_(0.5 * W[0]) + u_(T2c + float(np.sum(mu(w[1:], k2[1:])) * (1 + 1e-12))))
    ok = bool(np.all(xlo[1:] > 0)) and bool(np.all(np.isfinite([TV0, TV1, TV2])))
    res = dict(TV0=TV0, TV1=TV1, TV2=TV2, c0=0.5 * V[0], dc0=0.5 * U[0], d2c0=0.5 * W[0], n=n, ok=ok,
               maxM1=float(M1.max()), maxM12=float(M12.max()), J1=float(np.sum(dJ)), J12=float(np.sum(dJ12)))
    if detail:
        res.update(y=y, M1=M1, M12=M12, k0=k0, k1=k1, k2=k2, w=w, llo=llo, lhi=lhi)
    return res
