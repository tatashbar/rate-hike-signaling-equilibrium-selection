"""l5_sliver <f>: certified anchored-stage bounds on the SLIVER 0 < A0 <= A0b = 1e-12 (BOUND3 S5), uniform in A0.

Method (CLOSE45.md, Lemma L and Proposition S):
  * on y >= Y (first node Y, default 1e-6 >> A0b) we run the anchored engine of l4_b3_core.anchored_cell with
    the lower anchor value A0a := 0:  A >= c- y,  A <= A0b + c+ y;  lower path envelope from A0b (S6, monotone
    in A0), upper envelope lambda <= lambda*(D+) (the band).  Every per-cell enclosure is then valid for every
    A0 in (0, A0b];
  * on the layer [0, Y] we use the analytic bounds of Lemma L (x^2 >= K_x c+ y/u, refined Lemma U, decay
    exponents 1/c+ and D-/c+, f <= C4 y^4), all uniform in A0 in (0, A0b], evaluated in mpmath interval
    arithmetic with U = A0 + c+ Y as an interval;
  * TV = (atoms) + (layer integrals) + (engine sums over y >= Y).
Envelopes: as b4_anch (std, seg, mix, gt, gp at delta = 1/250000, M = 1/500) and as b3_anch (std at rb = 2e-5).
Uses only l4_b3_core / l4_b2_core / l4_rig (rigorous elementary functions) and mpmath iv (+, -, *, /, sqrt).
Writes l5_sliver_<f>.out and l5_sliver_<f>.json.
"""
import os, sys, time, math, json
import warnings
import numpy as np
import mpmath as mp
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore')
from l4_b3_core import (Ball, Envelope, u_, mu, ad, dv, dvl, ml, expu, fhat_up_on_loc, s_grid, C4, I)
from l4_b2_core import from_fr, fhat_lo_on, dn, up, BETA, KAPPA, PBAR, S_, RHO
import l4_rig as RIG

iv = mp.iv; iv.dps = 40
f = sys.argv[1] if len(sys.argv) > 1 else '0.4'
A0B = 1e-12
YL = float(os.environ.get('L5_Y', '1e-6'))
OUT = os.path.join(HERE, 'l5_sliver_%s' % f)
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def ivf(x):
    return iv.mpf(x)
def UB(x):
    return float(mp.mpf(x.b))


# --------------------------------------------------------------------------- Lemma L constants (layer [0, Y])
def layer_constants(B, a, b, Y, A0b, lstar=0.932):
    """Interval constants of Lemma L for the direction envelope |H| <= a, |H'| <= b."""
    cp = ivf(B.cp); cm = ivf(B.cm); Dm = ivf(B.Dm); Dp = ivf(B.Dp)
    A = ivf(a); Bb = ivf(b); Yi = ivf(Y)
    kap = cm / cp                                   # A >= kappa u,  u = A0 + c+ y
    g1 = 1 / cp; g2 = Dm / cp                       # decay exponents (Ehat_1 and the mu-propagator)
    Cm = B.Cm
    R_m = iv.mpf([float(Cm.R.lo), float(Cm.R.hi)]); r2_m = iv.mpf([float(Cm.r2.lo), float(Cm.r2.hi)])
    Rp = iv.mpf([float(B.Cp.R.lo), float(B.Cp.R.hi)])
    ls = ivf(lstar)
    assert UB(ls) < float(mp.mpf((R_m).a))
    mstar = min(mp.mpf(((R_m - ls) * (ls - r2_m)).a), mp.mpf(((R_m - ivf(0.5)) * (ivf(0.5) - r2_m)).a))
    xs = 2 * ls - 1
    Kx = min(8 * mstar, mp.mpf((xs * xs).a))
    Kx = iv.mpf(Kx)
    xhi = 2 * Rp - 1; xlo = 2 * R_m - 1
    rho = iv.mpf(UB(xhi / xlo))                      # band ratio, rounded up
    xhi_u = iv.mpf(UB(xhi))
    Ulo = cp * Yi; Uhi = ivf(A0b) + cp * Yi
    U = iv.mpf([mp.mpf(Ulo.a), mp.mpf(Uhi.b)])       # U = u(Y) = A0 + c+ Y over A0 in [0, A0b]
    q = iv.sqrt(U); U14 = iv.sqrt(q)                 # U^(1/2), U^(1/4)
    def Up(k):                                       # U^(k/4), k an integer
        r = iv.mpf(1)
        base = U14 if k >= 0 else 1 / U14
        for _ in range(abs(k)):
            r = r * base
        return r
    sK = iv.sqrt(Kx * cp)                            # 1/x <= u^(1/2) y^(-1/2) / sK
    Pp = 1 / sK; P = Pp / kap                         # 1/(x A) <= P u^(-1/2) y^(-1/2)
    M = (U * Bb + A / 2) / Dm                        # refined Lemma U: |mu| <= rho x M / (kappa u)
    c14 = 1 / iv.sqrt(iv.sqrt(cp))                   # c+^(-1/4)
    Y14 = iv.sqrt(iv.sqrt(Yi)); sY = iv.sqrt(Yi)
    F4 = 4 * c14 * Y14                               # int_y^Y u^-p t^-1/2 <= F4 u(y)^(1/4 - p)
    # second variation of lambda (Lemma L(d))
    s2 = (4 * Dp * rho * rho * M * M + 2 * A * Dp * rho * M + A * A) / (kap * kap)
    s1 = (2 * Bb * rho * M + 2 * A * Bb) / kap
    S2 = s2 / sK; S1 = s1 / sK; S0 = 2 * rho * M * A * cp / (kap * kap)
    R12 = (2 * S2 + 2 * S1 * U + S0 / iv.sqrt(cp)) / (kap * sK)      # |mu12|/x <= R12 / u^2
    # J(y) = int_y^Y |eps1| <= Jc u^(-5/4),  J12(y) <= J12c u^(-9/4)
    Jc = (2 * rho * M + A) * F4 / (kap * kap * sK) + (Bb * Yi / kap + A / (kap * kap)) * Up(1)
    E5 = (2 * R12 / kap + 8 * rho * rho * M * M / kap ** 3 + 4 * A * rho * M / kap ** 3 + 2 * A * A / kap ** 3) / sK
    J12c = E5 * F4 + (2 * A * Bb / (kap * kap * cp)) * Up(5) + (A * A / kap ** 3) * Up(1)
    G1c = (4 * rho * M + A) / kap                    # |gamma| <= G1c / u
    Psi1 = 2 * rho * M / kap                          # |psi| <= Psi1 / u
    Psi12 = 2 * R12 + 4 * rho * rho * M * M / (kap * kap)   # |psi12| <= Psi12 / u^2
    G2c = G1c * G1c + 4 * R12 + 8 * rho * rho * M * M / (kap * kap) + A * A / (kap * kap)
    IX = 2 * Pp * iv.sqrt(U * Yi)                    # int_0^Y 1/x
    L0c = ivf(C4) / (cp ** 4) * IX                    # int_y^Y Ehat f/x <= L0c u(y)^4
    NY = rho * xhi_u * xhi_u * M                     # |mu| x A at y = Y
    N12Y = xhi_u * (2 * sY * (S2 / (Ulo * iv.sqrt(Ulo)) + S1 / iv.sqrt(Ulo)) + S0 * Yi / (Ulo * Ulo))
    checks = dict(g1=UB(g1), g1_lo=float(mp.mpf(g1.a)), g2_lo=float(mp.mpf(g2.a)), Kx=float(mp.mpf(Kx.a)),
                  rho=UB(rho), kap=float(mp.mpf(kap.a)), mstar=float(mstar))
    assert checks['g1_lo'] > 4 and checks['g2_lo'] > 2 and Y <= 0.4
    return dict(U=U, Up=Up, P=P, Pp=Pp, M=M, rho=rho, kap=kap, cp=cp, Jc=Jc, J12c=J12c, G1c=G1c, G2c=G2c,
                Psi1=Psi1, Psi12=Psi12, R12=R12, L0c=L0c, NY=NY, N12Y=N12Y, sY=sY, Yi=Yi, checks=checks)


def layer_tv(LC, V1, U1, W1):
    """Atoms and layer integrals (Lemma L(f)) given the engine's node values at Y: V1 >= q(Y), U1 >= |dq(Y)|,
    W1 >= |d12 q(Y)|.  Returns upper bounds (floats) of (c0, int_0^Y |k|), first and second variations."""
    Up = LC['Up']; P = LC['P']; Pp = LC['Pp']; L0c = LC['L0c']; Jc = LC['Jc']; J12c = LC['J12c']
    G1c = LC['G1c']; G2c = LC['G2c']; Psi1 = LC['Psi1']; Psi12 = LC['Psi12']; R12 = LC['R12']
    rho = LC['rho']; M = LC['M']; kap = LC['kap']; cp = LC['cp']; sY = LC['sY']; Y = LC['Yi']
    V1 = ivf(V1); U1 = ivf(U1); W1 = ivf(W1); C4i = ivf(C4)
    two_sY = 2 * sY                                   # int_0^Y y^(-1/2)
    m1 = rho * M / kap                                # |mu|/x <= m1 / u
    # --- atoms  (u(0) = A0 <= U; (u/U)^g1 u^(-p) <= U^(-p))
    c0 = (L0c * Up(16) + V1) / 2
    dc0 = (L0c * (Jc * Up(11) + Psi1 * Up(12)) + U1 + Jc * V1 * Up(-5)) / 2
    d2c0 = (L0c * (Jc * Jc * Up(6) + 2 * Jc * Psi1 * Up(7) + Psi1 * Psi1 * Up(8) + J12c * Up(7) + Psi12 * Up(8))
            + W1 + 2 * Jc * U1 * Up(-5) + Jc * Jc * V1 * Up(-10) + J12c * V1 * Up(-9)) / 2
    # --- layer integrals
    sqc = iv.sqrt(cp)
    fx0 = C4i * Pp * Up(2) * Y ** 4 * sY * 2 / 9                  # int_0^Y f/x
    T0 = P * two_sY * (L0c * Up(14) + V1 * Up(-2)) + fx0 / 2
    q1 = L0c * (Jc * Up(9) + Psi1 * Up(10)) + U1 * Up(-2) + Jc * V1 * Up(-7)       # >= Q1 u^(-1/2)
    T1 = (P * two_sY * (G1c * (L0c * Up(10) + V1 * Up(-6)) + q1)
          + m1 * C4i * Pp / sqc * Y ** 4 / 4)
    q2 = (L0c * (Jc * Jc * Up(4) + 2 * Jc * Psi1 * Up(5) + Psi1 * Psi1 * Up(6) + J12c * Up(5) + Psi12 * Up(6))
          + W1 * Up(-2) + 2 * Jc * U1 * Up(-7) + Jc * Jc * V1 * Up(-12) + J12c * V1 * Up(-11))   # >= Q2 u^(-1/2)
    q1b = L0c * (Jc * Up(5) + Psi1 * Up(6)) + U1 * Up(-6) + Jc * V1 * Up(-11)      # >= Q1 u^(-3/2)
    T2 = (P * two_sY * (G2c * (L0c * Up(6) + V1 * Up(-10)) + 2 * G1c * q1b + q2)
          + (R12 + 4 * m1 * m1) * C4i * Pp / (sqc * cp) * Y ** 3 / 3)
    return dict(c0=UB(c0), dc0=UB(dc0), d2c0=UB(d2c0), T0=UB(T0), T1=UB(T1), T2=UB(T2))


# --------------------------------------------------------------------------- the engine on y >= Y, A0a = 0
def sliver_cell(B, E, A0b, Y, SC=1.0):
    a, b = B.a, B.b
    cm, cp, Dm, Dp = B.cm, B.cp, B.Dm, B.Dp
    LC = layer_constants(B, a, b, Y, A0b)
    cL = float(from_fr(1 - B.DLfr).mid())
    s_max = math.log1p(2.0 * cL / A0b) + 1e-9
    sg = s_grid(SC, s_max, getattr(E, 's_first', None))
    yg = (A0b / cL) * np.expm1(sg)                     # grid only
    yg = yg[(yg > Y * (1 + 1e-9)) & (yg < 2.0)]
    y = np.concatenate([[0.0, Y], yg, [2.0]])
    n = len(y) - 1
    ya, yb = y[:-1], y[1:]
    w = up(yb - ya); wl = np.maximum(dn(yb - ya), 0.0)
    Alo = dn(cm * ya); Ahi = up(A0b + up(cp * yb))     # A0 in [0, A0b]
    c_plo = float(from_fr(1 - B.Dmfr).lo)
    slo = RIG.log1p_lo(dn(dn(c_plo * ya) / A0b))
    llo = E.lam_lo(slo)
    lhi = np.full(n, E.Rp)                             # lambda <= lambda*(D+)  (band; the A0a -> 0 envelope)
    lhi = np.maximum(lhi, llo)
    xlo = np.maximum(dn(2 * llo - 1), 0.0); xhi = up(2 * lhi - 1)
    flo = fhat_lo_on(ya, yb); fhi = fhat_up_on_loc(ya, yb)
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
    Nn = UB(LC['NY']); N12n = UB(LC['N12Y'])           # Lemma L(c), L(d) at y = Y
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
    for j in range(n - 1, 0, -1):                       # cells j >= 1 only; cell 0 is the layer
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
    return dict(TV0=TV0, TV1=TV1, TV2=TV2, ok=ok, n=n, layer=Lr, V1=V[1], U1=U[1], W1=W[1],
                checks=LC['checks'], NY=UB(LC['NY']), N12Y=UB(LC['N12Y']), maxM1=float(M1.max()),
                maxM12=float(M12.max()))


if __name__ == '__main__':
    t0 = time.time()
    pr('l5_sliver f=%s: anchored sliver A0 in (0, %.0e], layer [0, Y], Y = %.1e; engine on [Y, 2] with A0a = 0'
       % (f, A0B, YL))
    res = {}
    # ---- BOUND4 envelopes (as b4_anch)
    delta = Fr(1, 250000); Mfr = Fr(1, 500)
    B = Ball(f, delta); C = B.CL
    SC = 1.0 if f == '0.4' else 19.70451767 / float(C.gam.hi)
    E = Envelope(B, SC)
    a, b = B.a, B.b
    eps_g = float(from_fr(BETA / KAPPA * delta).hi)
    cabs = float(from_fr(BETA / KAPPA * C.psi).hi)
    bM = float(from_fr(BETA / KAPPA * S_ * RHO * Mfr).hi)
    ENV = dict(std=(a, b), seg=(u_(2 * a), b), mix=(1.0, u_(b / (2 * a) * (1 + 1e-15))),
               gt=(eps_g, bM), gp=(u_(cabs + eps_g), bM))
    pr('  BOUND4 ball delta = %s: Dl in [%.10f, %.10f], c in [%.8g, %.8g]' % (delta, B.Dm, B.Dp, B.cm, B.cp))
    sup4 = {}
    for k, (A, Bv) in ENV.items():
        B.a, B.b = A, Bv
        r = sliver_cell(B, E, A0B, YL, SC)
        sup4[k] = dict(TV0=r['TV0'], TV1=r['TV1'], TV2=r['TV2'], ok=r['ok'])
        L = r['layer']
        pr('  %-4s (A,B)=(%.6g, %.6g): TV0 <= %.8g  TV1 <= %.8g  TV2 <= %.8g  ok=%s  cells=%d' %
           (k, A, Bv, r['TV0'], r['TV1'], r['TV2'], r['ok'], r['n']))
        pr('        layer: atoms (%.3e, %.3e, %.3e), integrals (%.3e, %.3e, %.3e); node Y: V %.3e U %.3e W %.3e;'
           ' N(Y) <= %.4g, N12(Y) <= %.4g' % (L['c0'], L['dc0'], L['d2c0'], L['T0'], L['T1'], L['T2'],
                                             r['V1'], r['U1'], r['W1'], r['NY'], r['N12Y']))
    pr('  Lemma L checks (std): %s' % sliver_cell.__name__ if False else
       '  Lemma L constants: 1/c+ >= %.4f, D-/c+ >= %.4f, K_x >= %.6f, rho_x <= %.8f, kappa >= %.8f'
       % (r['checks']['g1_lo'], r['checks']['g2_lo'], r['checks']['Kx'], r['checks']['rho'], r['checks']['kap']))
    B.a, B.b = a, b
    # ---- BOUND3 ball (as b3_anch): std at rb = 2e-5
    rb = Fr(2, 100000)
    B3 = Ball(f, rb); E3 = Envelope(B3, SC)
    r3 = sliver_cell(B3, E3, A0B, YL, SC)
    pr('  BOUND3 ball rb = %s, std (a,b)=(%.6g, %.6g): TV0 <= %.8g  TV1 <= %.8g  TV2 <= %.8g  ok=%s'
       % (rb, B3.a, B3.b, r3['TV0'], r3['TV1'], r3['TV2'], r3['ok']))
    okall = all(v['ok'] for v in sup4.values()) and r3['ok']
    pr('  all ok: %s   total %.0fs' % (okall, time.time() - t0))
    json.dump(dict(f=f, A0b=A0B, Y=YL, b4=dict(delta=str(delta), M=str(Mfr), env=ENV, sup=sup4),
                   b3=dict(rb=str(rb), TV0=r3['TV0'], TV1=r3['TV1'], TV2=r3['TV2'], ok=r3['ok']), ok=okall),
              open(OUT + '.json', 'w'), indent=1)
    open(OUT + '.out', 'w').write('\n'.join(LOG) + '\n')
