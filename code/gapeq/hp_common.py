"""hp_common: shared certified assembly for the hp_* scripts (H1PROPER.md).  Imported, never run; writes nothing.

load(f), f in {'0.4', '0.6'}, re-assembles from the certified upstream outputs (the same files and the same formulas
as l5_b4_x2.py (f = 0.4), f9_x2.py (f = 0.6) and c21_tz.py) every bound that H1PROPER.md needs, with the mixing weight
q kept as a FREE interval argument.  The q-free parts ("U-parts": the unconstrained block, which depends on P only)
are computed once; a row at q is  q * (constrained part) + (1 - q) * (U-part).  At q = q_N(f) the rows reproduce the
printed certified values (checked by assertions in the callers).

Outward-rounded mpmath.iv (dps 40) and exact Fractions only; printed upstream decimals are rounded outward by one unit
of their last digit.  Run the callers WITHOUT python -I (they import neighbours in code/).
"""
import os, sys, re, json
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
iv.dps = 40


def X(q):
    q = Fr(q); return iv.mpf(q.numerator) / q.denominator
def _parse(s):
    s = s.strip(); m = re.match(r'^([0-9.]+)(e[-+]?\d+)?$', s)
    mant, ex = m.group(1), m.group(2) or 'e0'
    nd = len(mant.split('.')[1]) if '.' in mant else 0
    return iv.mpf(mant + ex), iv.mpf('1e%d' % (int(ex[1:]) - nd))
def up_str(s):
    v, u = _parse(s); return v + u
def dn_str(s):
    v, u = _parse(s); return v - u
def U(x): return mp.mpf(x.b)
def L(x): return mp.mpf(x.a)
def Uiv(x): return iv.mpf(U(x))
def nf(x, d=6): return mp.nstr(U(x), d)
def nl(x, d=6): return mp.nstr(L(x), d)
def imax(*xs): return iv.mpf(max(U(x) for x in xs))
Z0 = iv.mpf(0)


def lamstar(D):
    sq = iv.sqrt(1 + 4 * D - 4 * D * D)
    return ((1 - 2 * D) + sq) / (4 * (1 - D))


class Band:
    """through-zero band constants for Dl in [Dm, Dp] (intervals)."""
    def __init__(s, Dm, Dp):
        s.Dm, s.Dp = Dm, Dp
        s.cm = 1 - Dp; s.cp = 1 - Dm
        s.llo = iv.mpf(L(lamstar(Dm))); s.lhi = iv.mpf(U(lamstar(Dp)))
        s.xlo = 2 * s.llo - 1; s.xhi = 2 * s.lhi - 1
        assert L(s.xlo) > 0
        s.xband = iv.mpf([L(s.xlo), U(s.xhi)])
        s.Blo = 1 + Dm * (1 / s.xhi ** 2 - 1); s.Bhi = 1 + Dp * (1 / s.xlo ** 2 - 1)
        s.g = s.Blo / s.cp; s.gp_ = Dm / (s.xhi ** 2 * s.cp)
        s.PhiDhi = s.llo + (1 - s.llo) / s.xlo; s.bhi = (1 - s.llo) / s.xlo
        s.Lam1 = Uiv(s.PhiDhi / s.Blo)
        s.PlD = 1 / s.xlo ** 2 - 1
        s.Pll = 4 * Dp / s.xlo ** 3
        s.K3x = Uiv(imax(abs(3 - 2 / s.xband)))
        assert U(s.g) > 1 and U(s.gp_) > 1


class TZ3:
    """Lemma TZ3 (C21.md section 3) constants on a band, for |Dl'| <= L1, |Dl''| <= L2 (copied from c21_tz.py)."""
    def __init__(s, Bd, L1, L2):
        s.B = Bd; s.L1, s.L2 = L1, L2
        ellA = Bd.Bhi * Bd.Lam1 * L1 / ((1 + Bd.g) * Bd.cm)
        ellB = Bd.PhiDhi * L1 / (Bd.Blo + Bd.cm)
        s.ell1 = imax(iv.mpf(0), iv.mpf(min(U(ellA), U(ellB))))
        s.ell2 = (Bd.Pll * s.ell1 ** 2 + Bd.K3x * L1 * s.ell1 + Bd.PhiDhi * L2) / (Bd.Blo + 2 * Bd.cm)
        s.Ttz = Bd.bhi + Bd.PhiDhi + s.ell1 / (Bd.xlo ** 2 * (Bd.gp_ + 1))
    def m(s, E):
        return (s.B.PhiDhi * E[1] + s.ell1 * E[0]) / s.B.Blo
    def mp_(s, E):
        Bd = s.B; A, Bv, Cc = E
        return ((Bd.Pll * s.ell1 + Bd.PlD * s.L1) * s.m(E) + (Bd.PlD * s.ell1 + s.ell1) * Bv + Bd.PhiDhi * Cc
                + s.ell2 * A) / (Bd.Blo + Bd.cm)
    def mij(s, Ei, Ej):
        Bd = s.B; mi, mj = s.m(Ei), s.m(Ej)
        return (Bd.Pll * mi * mj + Bd.PlD * (mi * Ej[1] + mj * Ei[1]) + Ei[0] * s.mp_(Ej) + Ej[0] * s.mp_(Ei)) / Bd.Blo
    def D2(s, Ei, Ej):
        Bd = s.B; mi, mj = s.m(Ei), s.m(Ej)
        sr = (mi * Ej[1] + mj * Ei[1]) / Bd.xlo ** 2 + 4 * Bd.Dp * mi * mj / Bd.xlo ** 3
        ss = Bd.Dp * (mi * Ej[0] + mj * Ei[0]) / (Bd.xlo ** 2 * Bd.cm)
        return ss / Bd.gp_ + sr / (Bd.gp_ + 1)
    def D3(s, Ei, Ej, Ek):
        Bd = s.B; xlo = Bd.xlo; Dp = Bd.Dp
        mi, mj, mk = s.m(Ei), s.m(Ej), s.m(Ek)
        mij, mik, mjk = s.mij(Ei, Ej), s.mij(Ei, Ek), s.mij(Ej, Ek)
        Ai, Aj, Ak = Ei[0], Ej[0], Ek[0]; Bi, Bj, Bk = Ei[1], Ej[1], Ek[1]
        ss = Dp / (xlo ** 2 * Bd.cm) * (mij * Ak + mik * Aj + mjk * Ai)
        sr = (4 / xlo ** 3 * (Bi * mj * mk + Bj * mi * mk + Bk * mi * mj) + (Bi * mjk + Bj * mik + Bk * mij) / xlo ** 2
              + 24 * Dp / xlo ** 4 * mi * mj * mk + 4 * Dp / xlo ** 3 * (mik * mj + mjk * mi + mij * mk))
        return ss / Bd.gp_ + sr / (Bd.gp_ + 1)


class Ctx:
    pass


def _common_consts(c, C):
    from l4_b2_core import BETA, KAPPA, SIGMA, RHO, S_, PBAR
    c.be = X(BETA); c.ka = X(KAPPA); c.rho = X(RHO); c.s_ = X(S_); c.sig = X(SIGMA); c.Pbar = X(PBAR)
    c.bk = c.be / c.ka; c.a = c.bk * c.Pbar; c.b = c.bk * c.s_ * c.rho
    c.psi = X(C.psi); c.cabs = c.bk * c.psi; c.DL = X(C.Dfr); c.cL = 1 - c.DL
    c.q0 = X(C.q); c.q0fr = Fr(C.q)
    c.A1c = 1 + c.be + c.sig * c.ka
    c.Lc = c.A1c * c.rho + c.be * c.rho ** 2
    c.CW = up_str(re.search(r'C_W <= ([0-9.e-]+)', open(os.path.join(HERE, 'b4_cw.out')).read()).group(1))
    c.C3 = up_str(re.search(r'C3_int <= ([0-9.e-]+)', open(os.path.join(HERE, 'c21_w3.out')).read()).group(1))
    c.cWp = c.bk * c.rho ** 2 * c.CW
    # ||f_e'||_L1 = 2 f_e(0), e = sum of four U[-1/5, 1/5]: f_e(0) = f_IH4(2) / (2/5) = (2/3) / (2/5) = 5/3 (exact)
    c.fe1 = X(Fr(10, 3))
    # |Pi_c'''| <= Nc3 ||P''||  (smoothing of the window expectation in p, H1PROPER.md Lemma K3(a))
    c.Nc3 = (c.A1c * c.rho ** 2 + c.be * c.rho ** 5) * c.fe1


def _spline_consts(c, Mo):
    cc = [x + [Fr(0)] * (4 - len(x)) for x in Mo.Pi.c]
    hs = Mo.Pi.hs
    jump = max(abs((2 * x[2] + 6 * x[3] * hs) - 2 * cc[i + 1][2]) for i, x in enumerate(cc[:-1]))
    assert jump == 0
    M2p = max(max(abs(2 * x[2]), abs(2 * x[2] + 6 * x[3] * hs)) for x in cc)
    M3p = max(abs(6 * x[3]) for x in cc)
    c.Mhat = X(2 * M2p); c.M3hat = X(4 * M3p)


def load(f):
    c = Ctx(); c.f = f
    import f9_common as F9
    if f == '0.4':
        Mo = F9.model(f)
    else:
        Mo, _psi = F9.register(f)
    from l4_b2_core import Calib
    from l4_b3_core import Ball
    C = Calib(f); c.C = C
    _common_consts(c, C); _spline_consts(c, Mo)
    be, ka, rho, bk, a, b, cabs = c.be, c.ka, c.rho, c.bk, c.a, c.b, c.cabs
    if f == '0.4':
        t2 = open(os.path.join(HERE, 'l4_b2_cert_0.4.out')).read()
    else:
        t2 = open(os.path.join(HERE, 'f9_b2_cert_%s.out' % f)).read()
        assert ('psi_hat = %s' % C.psi) in t2
    Rint = re.search(r'R = \[([0-9.e-]+), ([0-9.e-]+)\]', t2)
    R_hi = iv.mpf(Rint.group(2)) + iv.mpf('1e-15')
    negm = up_str(re.search(r'max negmass ([0-9.e-]+)', t2).group(1))
    Bst = up_str(re.search(r'B\* <= ([0-9.e-]+)', t2).group(1))
    t1m = up_str(re.search(r'max t1 ([0-9.e-]+)', t2).group(1))
    c.N3 = up_str(re.search(r'max N3 ([0-9.e-]+)', t2).group(1))
    c.Nc = up_str(re.search(r'N_c = sup_p .*?<= ([0-9.e-]+)', t2).group(1))
    minc = dn_str(re.search(r'inf_p int min\(A_c, B_c\) >= ([0-9.e-]+)', t2).group(1))
    c.N1ref = R_hi + 2 * negm; c.N2 = Bst + t1m
    c.Nc2 = c.A1c * rho ** 2 + be * rho ** 4 - 2 * rho ** 2 * iv.mpf(L(minc))
    # --------------------------------------------------------------- the set B and the slope data
    if f == '0.4':
        J = json.load(open(os.path.join(HERE, 'l4_b4_anch_0.4.json')))
        c.J = J
        delta = Fr(J['delta']); c.Mfr = Fr(J['M']); c.M = X(c.Mfr); c.dl = X(delta)
        tn = open(os.path.join(HERE, 'l5_b3_nk2.out')).read(); blk = tn.split('f = %s:' % f)[1]
        c.eps0 = up_str(re.search(r'eps0 <= ([0-9.e-]+)', blk).group(1))
        c.eta = up_str(re.search(r'eta <= ([0-9.e-]+)', blk).group(1))
        c.cap = dn_str(re.search(r'caps ([0-9.e-]+)\)', blk).group(1))
        c.r = c.dl - c.eps0
        c.dtz = c.dl
        x2 = open(os.path.join(HERE, 'l5_b4_x2_0.4.out')).read()
        c.thX_pr = up_str(re.search(r'theta_B = sup_\{P in B\} \|\|D\(P\)\|\|_X <= ([0-9.e-]+)', x2).group(1))
        c.dd2 = up_str(re.search(r"\|\|delta''\|\| <= \|\|S\(Pihat\)''\|\| \+ \|\|Pihat''\|\| <= ([0-9.e-]+)", x2).group(1))
        mi = re.search(r"sup_\{P in B\} \|\|S\(P\)''\|\| <= max\(through-zero ([0-9.e-]+), anchored ([0-9.e-]+)\)", x2)
        c.S2_pr = (up_str(mi.group(1)), up_str(mi.group(2)))
        c.pmin = c.psi - c.eps0; c.pmax = c.psi + c.eps0          # slopes of Pihat
        c.rdesc = 'r = %s, M = %s, every P has ||P - Pi_L||_X <= delta = %s' % (nf(c.r, 7), c.Mfr, delta)
    else:
        J = json.load(open(os.path.join(HERE, 'f9_anch_%s.json' % f)))
        assert J['ok'] and Fr(J['psi']) == C.psi and Fr(J['q']) == C.q
        c.J = J
        c.Mfr = Fr(J['M']); c.M = X(c.Mfr); c.r = X(Fr(J['r'])); c.dtz = X(Fr(J['dtz'])); c.dG = X(Fr(J['dG']))
        x2 = open(os.path.join(HERE, 'f9_x2_%s.out' % f)).read()
        c.thX_pr = up_str(re.search(r'theta_B = sup_\{P in B\} \|\|D\(P\)\|\|_X <= ([0-9.e-]+)', x2).group(1))
        c.eta = up_str(re.search(r"eta = \|\|delta'\|\| <= ([0-9.e-]+)", x2).group(1))
        mi = re.search(r"sup \|\|S\(P\)''\|\| <= max\(through-zero ([0-9.e-]+), anchored ([0-9.e-]+)\)", x2)
        c.S2_pr = (up_str(mi.group(1)), up_str(mi.group(2)))
        c.dd2 = imax(*c.S2_pr) + c.Mhat                          # crude ||delta''|| (as c21_tz)
        t1 = open(os.path.join(HERE, 'f9_b1_run_%s.out' % f)).read()
        sl = re.search(r'Pihat slopes in \[([0-9.e-]+), ([0-9.e-]+)\]', t1)
        c.pmin = dn_str(sl.group(1)); c.pmax = up_str(sl.group(2))
        capm = re.search(r'NL cap r < ([0-9.e-]+), G\'>0 cap r < ([0-9.e-]+)', x2)
        c.cap = iv.mpf(min(L(dn_str(capm.group(1))), L(dn_str(capm.group(2)))))
        c.rdesc = 'r = %s, M = %s (LOC radii, F95.md)' % (J['r'], c.Mfr)
    M = c.M; bM = b * M
    # --------------------------------------------------------------- through-zero: old rows (theta_B, S2) as certified
    if f == '0.4':
        Bl = Ball(f, delta)
        Dm = X(Bl.Dmfr); Dp = X(Bl.Dpfr); Dband = iv.mpf([L(Dm), U(Dp)])
        cm = 1 - Dp; cp = 1 - Dm
        llo = iv.mpf(L(lamstar(Dm))); lhi = iv.mpf(U(lamstar(Dp)))
        xlo = 2 * llo - 1; xhi = 2 * lhi - 1
        Blo = 1 + Dm * (1 / xhi ** 2 - 1); Bhi = 1 + Dp * (1 / xlo ** 2 - 1)
        g = Blo / cp; gp_ = Dm / (xhi ** 2 * cp)
        PhiDhi = llo + (1 - llo) / xlo; bhi = (1 - llo) / xlo
        sq = iv.sqrt(1 + 4 * Dband - 4 * Dband * Dband)
        num = (-2 + (4 - 8 * Dband) / (2 * sq)) * 4 * (1 - Dband) + 4 * ((1 - 2 * Dband) + sq)
        dls = num / (16 * (1 - Dband) ** 2); Lam1 = iv.mpf(max(abs(L(dls)), abs(U(dls))))
        def ellf(MM): return Bhi * Lam1 * (bk * rho ** 2 * c.CW * MM) / ((1 + g) * cm)
        def mfun(A, Bv, ell): return (PhiDhi * Bv + ell * A) / (cm * g)
        def V12(A1, B1, A2, B2, ell):
            m1 = mfun(A1, B1, ell); m2 = mfun(A2, B2, ell)
            sr = (m1 * B2 + m2 * B1) / xlo ** 2 + 4 * Dp * m1 * m2 / xlo ** 3
            ss = Dp * (m1 * A2 + m2 * A1) / (xlo ** 2 * cm)
            return ka * (2 * sr / (gp_ + 1) + ss / gp_)
        def Ttzf(ell): return bhi + PhiDhi + 2 * ell / xlo ** 2
        eg_tz = bk * c.dl
    else:
        Btz = Ball(f, Fr(J['dtz']))
        Dm = X(Btz.Dmfr); Dp = X(Btz.Dpfr); cm = 1 - Dp; cp = 1 - Dm
        llo = iv.mpf(L(lamstar(Dm))); lhi = iv.mpf(U(lamstar(Dp)))
        xlo = 2 * llo - 1; xhi = 2 * lhi - 1
        Blo = 1 + Dm * (1 / xhi ** 2 - 1); Bhi = 1 + Dp * (1 / xlo ** 2 - 1)
        g = Blo / cp; gp_ = Dm / (xhi ** 2 * cp)
        PhiDhi = llo + (1 - llo) / xlo; bhi = (1 - llo) / xlo
        Lam1 = Uiv(PhiDhi / Blo)
        def ellf(MM): return Bhi * Lam1 * (bk * rho ** 2 * c.CW * MM) / ((1 + g) * cm)
        def mfun(A, Bv, ell): return (PhiDhi * Bv + ell * A) / Blo
        def V12(A1, B1, A2, B2, ell):
            m1 = mfun(A1, B1, ell); m2 = mfun(A2, B2, ell)
            sr = (m1 * B2 + m2 * B1) / xlo ** 2 + 4 * Dp * m1 * m2 / xlo ** 3
            ss = Dp * (m1 * A2 + m2 * A1) / (xlo ** 2 * cm)
            return ka * (sr / (gp_ + 1) + ss / gp_)
        def Ttzf(ell): return bhi + PhiDhi + ell / (xlo ** 2 * (gp_ + 1))
        eg_tz = bk * c.dtz
    ell1 = ellf(M); c.Ttz_old = Ttzf(ell1)
    c.NtzU = be * rho * c.Ttz_old + rho * (cabs * V12(a, b, 1, 0, ell1) + V12(a, b, eg_tz, bM, ell1))
    def S2tzU(MM):
        ell = ellf(MM); bMM = b * MM
        return rho ** 2 * (be * Ttzf(ell) * MM + cabs ** 2 * V12(1, 0, 1, 0, ell) + 2 * cabs * V12(1, 0, eg_tz, bMM, ell)
                           + V12(eg_tz, bMM, eg_tz, bMM, ell))
    c.S2tzU = S2tzU
    # --------------------------------------------------------------- anchored rows (q-free U-parts)
    rows = []
    if f == '0.4':
        sup = J['sup']
        JS = json.load(open(os.path.join(HERE, 'l5_sliver_0.4.json')))
        assert JS['ok'] and JS['b4']['delta'] == J['delta'] and JS['b4']['M'] == J['M']
        for kk in sup:
            for qq in ('TV0', 'TV1', 'TV2'):
                sup[kk][qq] = max(sup[kk][qq], JS['b4']['sup'][kk][qq])
        c.sup = sup
        dl = c.dl; eps_g = bk * dl
        TV1s = iv.mpf(sup['std']['TV1']); TV2s = iv.mpf(sup['std']['TV2'])
        TV1seg = iv.mpf(sup['seg']['TV1']); TV2mixu = iv.mpf(sup['mix']['TV2'])
        TV1gt = iv.mpf(sup['gt']['TV1']); TV1gp = iv.mpf(sup['gp']['TV1']); TV2gp = iv.mpf(sup['gp']['TV2'])
        A2 = cabs + eps_g
        assert J['env']['gp'][0] >= float(U(A2)) * (1 - 1e-12) and J['env']['gp'][1] >= float(U(bM)) * (1 - 1e-12)
        assert J['env']['gt'][0] >= float(U(eps_g)) * (1 - 1e-12) and J['env']['gt'][1] >= float(U(bM)) * (1 - 1e-12)
        assert abs(J['env']['std'][0] - float(a.mid)) < 1e-12 and abs(J['env']['std'][1] - float(b.mid)) < 1e-12
        Tan = c.N1ref + dl * TV1seg
        TV2mix = 2 * a * dl * TV2mixu
        def e1(A, Bv, dd=None):
            mix = TV2mix if dd is None else 2 * a * dd * TV2mixu
            return (A * c.N3 + Bv * c.N2) / (1 - c.DL) + mix * A
        NanU = be * rho * Tan + rho * ka * (cabs * e1(a, b) + TV1s * eps_g)
        def S2anU(MM, Tan=Tan, eg=eps_g, e1=e1):
            return rho ** 2 * (be * Tan * MM + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, b * MM) + TV1gt * eg))
        rows.append(dict(tag='all A0 in (0, A0max] (l4_b4_anch + l5_sliver)', NanU=NanU, S2anU=S2anU, Tan=Tan, A2=A2,
                         TV1s=TV1s, TV2s=TV2s, TV1gp=TV1gp, TV2gp=TV2gp, gp_direct=True))
    else:
        cells = J['cells']; aG = U(a * c.dG)
        def nbr(i):
            cl = cells[i]; lo = cl['A0a'] - 2 * float(aG) * (1 + 1e-12); hi = cl['A0b'] + 2 * float(aG) * (1 + 1e-12)
            return [j for j, d in enumerate(cells) if d['A0b'] >= lo and d['A0a'] <= hi]
        for i, cl in enumerate(cells):
            dl = X(Fr(cl['delta'])); eg = bk * dl
            assert cl['eps_g'] >= float(U(eg)) * (1 - 1e-12) and cl['bM'] >= float(U(bM)) * (1 - 1e-12)
            NB = nbr(i)
            TV1N = iv.mpf(max(cells[j]['res']['std']['TV1'] for j in NB))
            TV2N = iv.mpf(max(cells[j]['res']['mix2']['TV2'] for j in NB))
            TV0c = iv.mpf(cl['res']['std']['TV0']); TV1c = iv.mpf(cl['res']['std']['TV1'])
            TV2c = iv.mpf(cl['res']['std']['TV2']); TV1gt = iv.mpf(cl['res']['gt']['TV1'])
            Tan = iv.mpf(min(U(c.N1ref + dl * TV1N), U(TV0c)))
            def e1(A, Bv, dl=dl, TV2N=TV2N): return (A * c.N3 + Bv * c.N2) / c.cL + a * dl * TV2N * A
            NanU = be * rho * Tan + rho * ka * cabs * e1(a, b) + rho * ka * TV1c * eg
            def S2anU(MM, Tan=Tan, eg=eg, e1=e1, TV1gt=TV1gt):
                return rho ** 2 * (be * Tan * MM + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, b * MM) + TV1gt * eg))
            A2c = cabs + eg
            tinc = imax(A2c / a, (b * M) / b)          # env(A2c, bM) inside tinc * env(a, b)
            assert U(M) <= L(A2c / a)
            rows.append(dict(tag='cell [%.3e, %.3e]' % (cl['A0a'], cl['A0b']), NanU=NanU, S2anU=S2anU, Tan=Tan, A2=A2c,
                             TV1s=TV1c, TV2s=TV2c, TV1gp=tinc * TV1c, TV2gp=tinc ** 2 * TV2c, gp_direct=False))
    c.rows = rows
    c.Tmax = imax(c.Ttz_old, *[rw['Tan'] for rw in rows])
    c.A2tz = cabs + bk * c.dtz
    return c


# ------------------------------------------------------------------- q-dependent rows
def thetaB(c, q):
    """sup_{P in B} ||D_q(P)||_X (rows of l5_b4_x2 / f9_x2 with q as an interval)."""
    tz = q * c.Nc + (1 - q) * c.NtzU
    an = imax(*[q * c.Nc + (1 - q) * rw['NanU'] for rw in c.rows])
    return imax(tz, an), tz, an


def S2sup(c, q, MM=None):
    """sup_{P in B} ||S_q(P)''|| <= max(through-zero, anchored) (same formulas as the certified invariance test)."""
    MM = c.M if MM is None else MM
    tz = q * c.Nc2 * MM + (1 - q) * c.S2tzU(MM)
    an = imax(*[q * c.Nc2 * MM + (1 - q) * rw['S2anU'](MM) for rw in c.rows])
    return imax(tz, an), tz, an


def tz3_obj(c, M2, M3):
    """Lemma TZ3 object on the through-zero band of the set (delta_tz), with ||P''|| <= M2, ||P'''|| <= M3."""
    from l4_b3_core import Ball
    Btz = Ball(c.f, Fr(c.J['delta']) if c.f == '0.4' else Fr(c.J['dtz']))
    Bd = Band(X(Btz.Dmfr), X(Btz.Dpfr))
    L1 = c.bk * c.rho ** 2 * c.CW * M2
    L2 = c.bk * imax(c.C3 * c.rho ** 2 * M2, iv.mpf(4) / 7 * c.rho ** 3 * M3)
    return TZ3(Bd, L1, L2)


def envs(c, M2, M3):
    """the slot envelopes (|F|, |F'|, |F''|) of C21.md section 1 (per unit of the norm indicated)."""
    E = Ctx()
    E.P1 = (c.A2tz, c.b * M2, c.cWp * M3)            # G_{P'}
    E.P2 = (c.bk * M2, c.b * M3, Z0)                  # G_{P''}
    E.h1 = (c.a, c.b, Z0); E.h2 = (Z0, Z0, c.cWp)     # G_h  per ||h'|| / per ||h''||
    E.hp1 = (c.bk, Z0, Z0); E.hp2 = (Z0, c.b, Z0)     # G_h' per ||h'|| / per ||h''||
    return E


def c21_rows(c, q, M2, M3):
    """theta2, C21 on B3(M2, M3) at q (C21.md Theorem C21 with q free); returns (th2, C21, th2_tz, th2_an, C21_tz, C21_an)."""
    T = tz3_obj(c, M2, M3); E = envs(c, M2, M3)
    be, ka, rho = c.be, c.ka, c.rho
    d3_1 = T.D3(E.h1, E.P1, E.P1); d3_2 = T.D3(E.h2, E.P1, E.P1)
    d2a_1 = T.D2(E.hp1, E.P1); d2a_2 = T.D2(E.hp2, E.P1); d2b_1 = T.D2(E.h1, E.P2)
    th2tz = q * c.Nc2 + (1 - q) * (be * rho ** 2 * T.Ttz + ka * rho ** 2 * (d3_2 + 2 * d2a_2))
    c21tz = (1 - q) * ka * rho ** 2 * (d3_1 + 2 * d2a_1 + d2b_1)
    th2an = imax(*[q * c.Nc2 + (1 - q) * be * rho ** 2 * rw['Tan'] for rw in c.rows])
    c21an = Z0
    for rw in c.rows:
        A2 = rw['A2']
        if rw['gp_direct']:
            TV1G = rw['TV1gp']
        else:
            TV1G = rw['TV1gp']
        assert U(M2) <= L(A2 / c.a)
        cr = (1 - q) * rho ** 2 * (ka * (A2 / c.a) * rw['TV2s'] * A2 + 2 * be * TV1G + be * M2 * rw['TV1s'])
        c21an = imax(c21an, cr)
    return imax(th2tz, th2an), imax(c21tz, c21an), th2tz, th2an, c21tz, c21an, T


# ------------------------------------------------------------------- H1PROPER.md: new bounds
def lam_coeffs(c, q, M2, M3):
    """Theorem H1' (H1PROPER.md section 2): for P0, P1 in B3(M2, M3), g = P1 - P0, h odd W^{2,inf}:
        ||(D(P1) - D(P0)) h||_X <= (1-q) Lambda(h, g),
        Lambda_tz = a11 ||h'|| ||g'|| + a12 (||h'|| ||g''|| + ||h''|| ||g'||) + a22 ||h''|| ||g''||,
        Lambda_an = lan ||h'|| ||g'||  (max over anchored rows).
    Returns dict with the q-free coefficients and (1-q) times them."""
    T = tz3_obj(c, M2, M3); E = envs(c, M2, M3); ka, rho, be = c.ka, c.rho, c.be
    a11 = ka * rho * (T.D3(E.h1, E.h1, E.P1) + 2 * T.D2(E.h1, E.hp1))
    a12 = ka * rho * (T.D3(E.h1, E.h2, E.P1) + T.D2(E.h1, E.hp2) + T.D2(E.h2, E.hp1))
    a21 = ka * rho * (T.D3(E.h2, E.h1, E.P1) + T.D2(E.h2, E.hp1) + T.D2(E.h1, E.hp2))
    a22 = ka * rho * (T.D3(E.h2, E.h2, E.P1) + 2 * T.D2(E.h2, E.hp2))
    lan = imax(*[rho * (ka * rw['A2'] * rw['TV2s'] + 2 * be * rw['TV1s']) for rw in c.rows])
    oq = 1 - q
    return dict(T=T, a11=a11, a12=imax(a12, a21), a22=a22, lan=lan, oq=oq)


def K3sup(c, q, M2, M3):
    """Lemma K3 (H1PROPER.md section 4): sup_{P in B3(M2, M3)} ||S_q(P)'''|| <= q Nc3 M2 + (1-q) max(K3_tz, K3_an)."""
    T = tz3_obj(c, M2, M3); E = envs(c, M2, M3); ka, rho, be, bk = c.ka, c.rho, c.be, c.bk
    k3tz = ka * rho ** 3 * (T.D3(E.P1, E.P1, E.P1) + 3 * T.D2(E.P1, E.P2) + T.Ttz * bk * M3)
    k3an = imax(*[rho ** 3 * (ka * rw['TV2gp'] * rw['A2'] + 3 * be * rw['TV1gp'] * M2 + be * rw['Tan'] * M3)
                  for rw in c.rows])
    assert U(M2) <= L(c.M)                            # the gp envelope (A2, b M) of the engine / the inclusion
    for rw in c.rows:
        assert U(M2) <= L(rw['A2'] / c.a)
    tot = q * c.Nc3 * M2 + (1 - q) * imax(k3tz, k3an)
    return tot, k3tz, k3an


def Dq_bounds(c, M2):
    """sup over the set of ||(Pi_c - Pi_u)[P]||_X and of ||(Pi_c - Pi_u)[P]''|| (the q-derivative of S_q)."""
    ka, rho, be, bk = c.ka, c.rho, c.be, c.bk
    pmx = c.pmax + c.r; pmn = c.pmin - c.r
    A2max = imax(c.A2tz, *[rw['A2'] for rw in c.rows])
    Pc1 = c.A1c * rho * pmx - be * rho ** 2 * pmn + ka            # sup |Pi_c[P]'|  (Pi_c' > 0 here)
    Pu1 = ka * rho * c.Tmax * A2max                               # sup |Pi_u[P]'| = kappa rho |<T, G_{P'}>|
    Pc2 = c.Nc2 * M2
    Pu2 = imax(c.S2tzU(M2), *[rw['S2anU'](M2) for rw in c.rows])
    return Pc1 + Pu1, Pc2 + Pu2, Pc1, Pu1
