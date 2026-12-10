"""qm_core: shared pieces of the qm_* chain (QM.md).  Imported, never run; writes nothing.

1. QBall: the field band of a slope-norm ball around a LINEAR base point psi_c p (psi_c rational), or any rational
   band [D-, D+] given directly.  It carries exactly the attributes that l4_b3_core.anchored_cell / Envelope use
   (a, b, cm, cp, Dm, Dp, DLfr, Dmfr, Dpfr, Cm, Cp), so the rigorous anchored engine (BOUND3 Prop. 4) runs
   UNCHANGED on a band that is not centred at a D_L of a gap point f.  DLfr (= the band centre) is used by the
   engine only to place grid nodes.
2. qm_layer_constants / qm_sliver_cell: copies of l5_sliver.layer_constants / sliver_cell (CLOSE45.md Lemma L,
   Proposition S) with the constant l* of Lemma L(b) a PARAMETER (l5_sliver hard-codes l* = 0.932, which requires
   lambda*(D-) > 0.932, false on the D_M = 0.9 band where lambda*(0.9) = 0.91548).  Lemma L(b) holds for every
   l* in (1/2, lambda*(D-)): x^2 >= min(8 m* sigma, (2l*-1)^2) >= K_x c+ y/u with m* = min_{[1/2,l*]}(R-v)(v-r2)
   at D-, K_x = min(8 m*, (2l*-1)^2) (the proof in CLOSE45.md uses l* only there).  best_lstar picks l* on a grid
   to maximise K_x (any admissible choice is valid).  layer_tv is imported unchanged from l5_sliver (it reads only
   the constants dict).
3. Calibration constants (exact Fractions) and D <-> psi <-> k maps of the linear branch.

All arithmetic as in the l4_/l5_ chain: outward-rounded floats via l4_rig, mpmath iv (+,-,*,/,sqrt), Fractions.
"""
import os, sys, math
import numpy as np
import mpmath as mp
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, '..', 'gapeq'))
sys.dont_write_bytecode = True
from l4_b2_core import from_fr, fhat_lo_on, dn, up, BETA, KAPPA, PBAR, S_, RHO, SIGMA
from l4_b3_core import (CalibD, Envelope, u_, mu, ad, dv, dvl, ml, expu, fhat_up_on_loc, s_grid, C4, I)
import l4_rig as RIG
_saved_argv = sys.argv
sys.argv = [sys.argv[0]]                 # l5_sliver reads sys.argv[1] at import (harmless default '0.4')
from l5_sliver import layer_tv           # unchanged: depends only on the constants dict
sys.argv = _saved_argv
iv = mp.iv

AFR = BETA / KAPPA * PBAR                # a = 7.92
BFR = BETA / KAPPA * S_ * RHO            # b = 3.96
DMFR = 1 - RHO * (1 - S_)                # D_M = 9/10
PSIS = KAPPA * (1 - S_) / (S_ * BETA * RHO)   # psi_s = 5/99


def psi_of_D(D):
    """slope of the linear branch with constant field D:  D = s + (beta/kappa) psi rho s."""
    return (Fr(D) - S_) * KAPPA / (BETA * RHO * S_)


def k_of_D(D):
    D = Fr(D); return (D - S_) / (S_ * (1 - D))


def fup(x):
    return float(from_fr(Fr(x)).hi)


class QBall:
    """field band Dl in [Dmfr, Dpfr] (Fractions); centre Dcfr (grid placement only)."""

    def __init__(self, Dmfr, Dpfr, Dcfr=None):
        self.Dmfr = Fr(Dmfr); self.Dpfr = Fr(Dpfr)
        self.DLfr = Fr(Dcfr) if Dcfr is not None else (self.Dmfr + self.Dpfr) / 2
        assert S_ < self.Dmfr <= self.DLfr <= self.Dpfr < 1
        self.cm = float(from_fr(1 - self.Dpfr).lo)
        self.cp = float(from_fr(1 - self.Dmfr).hi)
        self.Dm = float(from_fr(self.Dmfr).lo); self.Dp = float(from_fr(self.Dpfr).hi)
        self.a = fup(AFR); self.b = fup(BFR)
        self.Cm = CalibD(self.Dmfr); self.Cp = CalibD(self.Dpfr); self.Cc = CalibD(self.DLfr)
        self.lsm = self.Cm.R; self.lsp = self.Cp.R
        self.gam = float(self.Cc.gam.hi)
        self.SC = 19.70451767 / self.gam      # grid scale, as f9_anch

    @staticmethod
    def around(Dcfr, rfr):
        """band of the slope ball ||P - psi(Dc) p||_X <= r:  Dl in Dc -+ b r (RESULT Lemma 2(c))."""
        Dc = Fr(Dcfr); r = Fr(rfr)
        return QBall(Dc - BFR * r, Dc + BFR * r, Dc)


# --------------------------------------------------------------------------- Lemma L with l* a parameter
def ivf(x):
    return iv.mpf(x)


def UB(x):
    return float(mp.mpf(x.b))


def best_lstar(B):
    """l* in (1/2, lambda*(D-)) maximising K_x = min(8 m*, (2l*-1)^2) on a float grid (validity: any l* works)."""
    Cm = B.Cm
    R_m = iv.mpf([float(Cm.R.lo), float(Cm.R.hi)]); r2_m = iv.mpf([float(Cm.r2.lo), float(Cm.r2.hi)])
    best = None
    for t in np.linspace(0.6, float(Cm.R.lo) - 1e-4, 400):
        ls = ivf(float(t))
        if not UB(ls) < float(mp.mpf(R_m.a)):
            continue
        mstar = min(mp.mpf(((R_m - ls) * (ls - r2_m)).a), mp.mpf(((R_m - ivf(0.5)) * (ivf(0.5) - r2_m)).a))
        xs = 2 * ls - 1
        Kx = min(8 * mstar, mp.mpf((xs * xs).a))
        if best is None or Kx > best[1]:
            best = (float(t), Kx)
    return best[0]


def qm_layer_constants(B, a, b, Y, A0b, lstar):
    """= l5_sliver.layer_constants with l* = lstar (Lemma L constants, |H| <= a, |H'| <= b)."""
    cp = ivf(B.cp); cm = ivf(B.cm); Dm = ivf(B.Dm); Dp = ivf(B.Dp)
    A = ivf(a); Bb = ivf(b); Yi = ivf(Y)
    kap = cm / cp
    g1 = 1 / cp; g2 = Dm / cp
    Cm = B.Cm
    R_m = iv.mpf([float(Cm.R.lo), float(Cm.R.hi)]); r2_m = iv.mpf([float(Cm.r2.lo), float(Cm.r2.hi)])
    Rp = iv.mpf([float(B.Cp.R.lo), float(B.Cp.R.hi)])
    ls = ivf(lstar)
    assert UB(ls) < float(mp.mpf((R_m).a)) and lstar > 0.5
    mstar = min(mp.mpf(((R_m - ls) * (ls - r2_m)).a), mp.mpf(((R_m - ivf(0.5)) * (ivf(0.5) - r2_m)).a))
    xs = 2 * ls - 1
    Kx = min(8 * mstar, mp.mpf((xs * xs).a))
    Kx = iv.mpf(Kx)
    xhi = 2 * Rp - 1; xlo = 2 * R_m - 1
    rho = iv.mpf(UB(xhi / xlo))
    xhi_u = iv.mpf(UB(xhi))
    Ulo = cp * Yi; Uhi = ivf(A0b) + cp * Yi
    U = iv.mpf([mp.mpf(Ulo.a), mp.mpf(Uhi.b)])
    q = iv.sqrt(U); U14 = iv.sqrt(q)
    def Up(k):
        r = iv.mpf(1)
        base = U14 if k >= 0 else 1 / U14
        for _ in range(abs(k)):
            r = r * base
        return r
    sK = iv.sqrt(Kx * cp)
    Pp = 1 / sK; P = Pp / kap
    M = (U * Bb + A / 2) / Dm
    c14 = 1 / iv.sqrt(iv.sqrt(cp))
    Y14 = iv.sqrt(iv.sqrt(Yi)); sY = iv.sqrt(Yi)
    F4 = 4 * c14 * Y14
    s2 = (4 * Dp * rho * rho * M * M + 2 * A * Dp * rho * M + A * A) / (kap * kap)
    s1 = (2 * Bb * rho * M + 2 * A * Bb) / kap
    S2 = s2 / sK; S1 = s1 / sK; S0 = 2 * rho * M * A * cp / (kap * kap)
    R12 = (2 * S2 + 2 * S1 * U + S0 / iv.sqrt(cp)) / (kap * sK)
    Jc = (2 * rho * M + A) * F4 / (kap * kap * sK) + (Bb * Yi / kap + A / (kap * kap)) * Up(1)
    E5 = (2 * R12 / kap + 8 * rho * rho * M * M / kap ** 3 + 4 * A * rho * M / kap ** 3 + 2 * A * A / kap ** 3) / sK
    J12c = E5 * F4 + (2 * A * Bb / (kap * kap * cp)) * Up(5) + (A * A / kap ** 3) * Up(1)
    G1c = (4 * rho * M + A) / kap
    Psi1 = 2 * rho * M / kap
    Psi12 = 2 * R12 + 4 * rho * rho * M * M / (kap * kap)
    G2c = G1c * G1c + 4 * R12 + 8 * rho * rho * M * M / (kap * kap) + A * A / (kap * kap)
    IX = 2 * Pp * iv.sqrt(U * Yi)
    L0c = ivf(C4) / (cp ** 4) * IX
    NY = rho * xhi_u * xhi_u * M
    N12Y = xhi_u * (2 * sY * (S2 / (Ulo * iv.sqrt(Ulo)) + S1 / iv.sqrt(Ulo)) + S0 * Yi / (Ulo * Ulo))
    checks = dict(g1=UB(g1), g1_lo=float(mp.mpf(g1.a)), g2_lo=float(mp.mpf(g2.a)), Kx=float(mp.mpf(Kx.a)),
                  rho=UB(rho), kap=float(mp.mpf(kap.a)), mstar=float(mstar), lstar=lstar)
    assert checks['g1_lo'] > 4 and checks['g2_lo'] > 2 and Y <= 0.4
    return dict(U=U, Up=Up, P=P, Pp=Pp, M=M, rho=rho, kap=kap, cp=cp, Jc=Jc, J12c=J12c, G1c=G1c, G2c=G2c,
                Psi1=Psi1, Psi12=Psi12, R12=R12, L0c=L0c, NY=NY, N12Y=N12Y, sY=sY, Yi=Yi, checks=checks)


def qm_sliver_cell(B, E, A0b, Y, SC, lstar):
    """= l5_sliver.sliver_cell with Lemma L's l* = lstar (Proposition S: engine on [Y, 2] with A0a = 0)."""
    a, b = B.a, B.b
    cm, cp, Dm, Dp = B.cm, B.cp, B.Dm, B.Dp
    LC = qm_layer_constants(B, a, b, Y, A0b, lstar)
    cL = float(from_fr(1 - B.DLfr).mid())
    s_max = math.log1p(2.0 * cL / A0b) + 1e-9
    sg = s_grid(SC, s_max, getattr(E, 's_first', None))
    yg = (A0b / cL) * np.expm1(sg)
    yg = yg[(yg > Y * (1 + 1e-9)) & (yg < 2.0)]
    y = np.concatenate([[0.0, Y], yg, [2.0]])
    n = len(y) - 1
    ya, yb = y[:-1], y[1:]
    w = up(yb - ya); wl = np.maximum(dn(yb - ya), 0.0)
    Alo = dn(cm * ya); Ahi = up(A0b + up(cp * yb))
    c_plo = float(from_fr(1 - B.Dmfr).lo)
    slo = RIG.log1p_lo(dn(dn(c_plo * ya) / A0b))
    llo = E.lam_lo(slo)
    lhi = np.full(n, E.Rp)
    lhi = np.maximum(lhi, llo)
    xlo = np.maximum(dn(2 * llo - 1), 0.0); xhi = up(2 * lhi - 1)
    fhi = fhat_up_on_loc(ya, yb)
    with np.errstate(divide='ignore', invalid='ignore'):
        PhiD_hi = up(llo + dv(1 - llo, xlo))
        PhiD_lo = dn(lhi + dvl(dn(1 - lhi), xhi))
        Phi_hi = up(up(Dp * PhiD_hi) - llo)
        Phi_lo = dn(dn(Dm * PhiD_lo) - lhi)
        absPhi = np.maximum(np.abs(Phi_hi), np.abs(Phi_lo))
        xPhiD = np.minimum(1.0, mu(xhi, PhiD_hi))
        xPhi = np.minimum(2.0, mu(xhi, absPhi))
        iA = up(1.0 / Alo)
        ix = up(1.0 / xlo)
        absPl = ad(mu(Dp, ix, ix), cp)
        Pll = mu(4.0 * Dp, ix, ix, ix)
        PlD = mu(ix, ix)
    Clo = ml(wl, ad(dvl(1.0, mu(xhi, Ahi)), dvl(cm, Ahi)))
    edec = np.minimum(1.0, expu(-Clo))
    M1 = np.zeros(n); M12 = np.zeros(n); E1 = np.zeros(n); E12 = np.zeros(n)
    S1 = ad(mu(xPhiD, b), mu(xPhi, a, iA))
    Nn = UB(LC['NY']); N12n = UB(LC['N12Y'])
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
    phi = dv(fhi, xlo)
    psi1 = mu(2.0, M1, ix); psi12 = ad(mu(2.0, M12, ix), mu(4.0, M1, M1, ix, ix))
    cV = mu(w, phi); cU = mu(w, phi, ad(dJ, psi1))
    cW = mu(w, phi, ad(mu(ad(dJ, psi1), ad(dJ, psi1)), dJ12, psi12))
    V = np.zeros(n + 1); U = np.zeros(n + 1); W = np.zeros(n + 1)
    Vb = np.zeros(n); Ub = np.zeros(n); Wb = np.zeros(n)
    for j in range(n - 1, 0, -1):
        dj = float(dJ[j]); dj12 = float(dJ12[j])
        tV = V[j + 1]; tU = u_(U[j + 1] + u_(dj * tV))
        tW = u_(u_(W[j + 1] + u_(2 * dj * U[j + 1])) + u_(u_(u_(dj * dj) + dj12) * tV))
        Vb[j] = u_(cV[j] + tV); Ub[j] = u_(cU[j] + tU); Wb[j] = u_(cW[j] + tW)
        e = float(edec[j])
        V[j] = u_(cV[j] + u_(e * tV)); U[j] = u_(cU[j] + u_(e * tU)); W[j] = u_(cW[j] + u_(e * tW))
    g = mu(lhi, ix, iA)
    G1 = ad(dv(M1, llo), mu(2.0, M1, ix), mu(a, iA))
    k0 = ad(mu(g, Vb), mu(up(1 - llo), phi))
    k1 = ad(mu(g, G1, Vb), mu(g, Ub), mu(M1, phi, ix))
    G2 = ad(mu(G1, G1), dv(M12, llo), mu(2.0, M12, ix), dv(mu(M1, M1), mu(llo, llo)), mu(4.0, M1, M1, ix, ix),
            mu(a, a, iA, iA))
    k2 = ad(mu(g, G2, Vb), mu(2.0, g, G1, Ub), mu(g, Wb), mu(M12, phi, ix), mu(4.0, M1, M1, phi, ix, ix))
    Lr = layer_tv(LC, V[1], U[1], W[1])
    s0 = float(np.sum(mu(w[1:], k0[1:]))) * (1 + 1e-12)
    s1 = float(np.sum(mu(w[1:], k1[1:]))) * (1 + 1e-12)
    s2 = float(np.sum(mu(w[1:], k2[1:]))) * (1 + 1e-12)
    TV0 = u_(u_(Lr['c0'] + Lr['T0']) + s0)
    TV1 = u_(u_(Lr['dc0'] + Lr['T1']) + s1)
    TV2 = u_(u_(Lr['d2c0'] + Lr['T2']) + s2)
    ok = bool(np.all(xlo[1:] > 0)) and bool(np.all(np.isfinite([TV0, TV1, TV2])))
    return dict(TV0=TV0, TV1=TV1, TV2=TV2, ok=ok, n=n, layer=Lr, checks=LC['checks'])
