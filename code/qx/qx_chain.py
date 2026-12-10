"""qx_chain <Elo> <Ehi> <tag> [dD0] [tmax]: resumable continuation of the conventional branch with MIDPOINT GLUE (QX.md).

Covers the D-interval [Elo, Ehi] (exact rationals; Elo, Ehi are 'half points') by balls j = 1, 2, ... with
    half point Dbar_{j-1/2} = Dm_j  <  base point D_j  <  half point Dbar_{j+1/2} = Dp_j   (Dm_1 = Elo, Dp_last = Ehi,
    Dm_{j+1} = Dp_j), all exact Fractions, D_j = (Dm_j + Dp_j)/2.
Ball j (QM.md section 6 rows, unchanged): B_j = {||P - psi_j p||_X <= r_j, ||P''|| <= M}, M = 3/500, r_j <= 1/10000 on a
grid, q in Q_j = [q(Dm_j), q(Dp_j)] (outward), so |q - q_j| <= h_j := max(q_j - q(Dm_j), q(Dp_j) - q_j) on Q_j and
QM.md Lemma DEF gives ||S_q(psi_j p) - psi_j p||_X <= eta_j + h_j Dq_j.  Tests:
    theta_j(Q_j) < 1,  theta_j r_j + eta_j + h_j Dq_j <= r_j,  S2(Q_j) <= M,  caps (NL, G' > 0),
and for the midpoint glue (QX.md Lemma MG) at the upper half point Dbar = Dp_j, q_bar = q(Dbar):
    etabar = (1 - q_bar) beta rho psibar RmT(Dbar)   (QM.md Lemma DEF at Dbar with q = q(Dbar); RmT by qx_core.rmt_only),
    rhobar_j = etabar/(1 - theta_j),   rhobar_j + |psibar - psi_j| <= r_j    (so B(psibar p, rhobar_j) is inside B_j),
and, when ball j-1 is known in this run, the incoming glue  rhobar_{j-1} + |psi(Dm_j) - psi_j| <= r_j.
The engine (BOUND3 Prop. 4 / CLOSE45 Prop. S, l* by QM Lemma L*) runs on bands of D (cached in the state file) that
contain D_j -+ b r_max, with A0 <= (1 - D) d0max(D) + a r_max at the top of the band; every engine quantity is monotone
under inclusion of band, cell and envelope (QM.md section 6), so a band bounds every ball whose field band it contains.
BOUND2 data at D_j: qx_b2.b2_data (= qm_b2.b2_data bitwise, faster).

RESUMABLE: the state qx_chain_<tag>.json is rewritten (atomically) after every ball and every engine band; a restart
with the same arguments continues from the last certified ball.  The run stops by itself after tmax seconds (default
1500) and can then be restarted.  qx_chain_<tag>.out is the cumulative log.  Run without python -I.
"""
import os, sys, time, json, math
import warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import numpy as np
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
ELO = Fr(sys.argv[1]); EHI = Fr(sys.argv[2]); TAG = sys.argv[3]
DD0 = Fr(sys.argv[4]) if len(sys.argv) > 4 else Fr(8, 100000)
TMAX = float(sys.argv[5]) if len(sys.argv) > 5 else 1500.0
MFR = Fr(sys.argv[6]) if len(sys.argv) > 6 else Fr(3, 500)
_argv = sys.argv; sys.argv = [sys.argv[0]]
import hp_common as H
from hp_common import X, U, L, nf, imax, Band, TZ3, lamstar
import qm_core as Q
import qx_b2, qm_b2, qx_core
from l4_b3_core import Envelope, anchored_cell, u_
from l4_b2_core import BETA, KAPPA, RHO, S_
sys.argv = _argv
mp.mp.dps = 40                      # so that hp_common.U/L (mp.mpf of iv endpoints, iv.dps = 40) are exact
OUTDIR = os.environ.get('QX_OUTDIR', HERE)
OUT = os.path.join(OUTDIR, 'qx_chain_%s' % TAG)
t0 = time.time()
LOGF = open(OUT + '.out', 'a')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()
c = H.load('0.4')
be, ka, rho, s_, sig, bk, a, b = c.be, c.ka, c.rho, c.s_, c.sig, c.bk, c.a, c.b
RFR = Fr(1, 10000)
r = X(RFR); M = X(MFR)
RGRID = [Fr(k, 1000000) for k in range(20, 101, 2)]
DEN = 10 ** 8                       # denominators of the chosen D's


def fu(x):
    """float >= the real x (x an mpf)."""
    f = float(x)
    if mp.mpf(f) < x:
        f = math.nextafter(f, math.inf)
    return f


def fd(x):
    """float <= the real x (x an mpf)."""
    f = float(x)
    if mp.mpf(f) > x:
        f = math.nextafter(f, -math.inf)
    return f


def base(D):
    D = Fr(D); psi = X(Q.psi_of_D(D)); Dv = X(D)
    R = lamstar(Dv); psiu = be * rho * R * psi
    psic = c.A1c * rho * psi - be * rho ** 2 * psi + ka
    qj = (psi - psiu) / (psic - psiu)
    d0m = Fr(4, 5) * Q.k_of_D(D) - 1
    return dict(D=D, Dv=Dv, psi=psi, psiu=psiu, psic=psic, q=qj, d0max=d0m)


def A0need(D):
    return Q.fup((1 - D) * (Fr(4, 5) * Q.k_of_D(D) - 1) + Q.AFR * RFR)


def engine(Dlo, Dhi):
    """engine sups on the band [Dlo, Dhi] (Fractions), A0 in (0, A0need(top centre)]; as qm_chain.engine."""
    B = Q.QBall(Dlo, Dhi, (Dlo + Dhi) / 2); E = Envelope(B, B.SC); ls = Q.best_lstar(B)
    A0max = u_(A0need(Dhi - Q.BFR * RFR) * (1 + 1e-12))
    aa, bb = B.a, B.b
    env = dict(std=(aa, bb), mix2=(1.0, u_(bb / aa * (1 + 1e-15))), gt=(Q.fup(BETA / KAPPA * RFR), Q.fup(Q.BFR * MFR)))
    edges = [1e-12]
    while edges[-1] < A0max:
        edges.append(min(edges[-1] * 1.5, A0max))
    sup = {k: dict(TV0=0.0, TV1=0.0, TV2=0.0) for k in env}; ok = True
    cells = [('sliver', 0.0, 1e-12)] + [('cell', edges[i], u_(edges[i + 1])) for i in range(len(edges) - 1)]
    for kind, A0a, A0b in cells:
        for kname, (A, Bv) in env.items():
            B.a, B.b = A, Bv
            rr = Q.qm_sliver_cell(B, E, A0b, 1e-6, B.SC, ls) if kind == 'sliver' else anchored_cell(B, E, A0a, A0b, SC=B.SC)
            ok = ok and bool(rr['ok'])
            for t in ('TV0', 'TV1', 'TV2'):
                sup[kname][t] = max(sup[kname][t], float(rr[t]))
    B.a, B.b = aa, bb
    assert cells[-1][2] >= A0max
    return dict(Dlo=str(Dlo), Dhi=str(Dhi), band=(B.Dm, B.Dp), A0max=A0max, sup=sup, ok=bool(ok), lstar=ls,
                ncells=len(cells), env={k: list(v) for k, v in env.items()})


def save(state):
    tmp = OUT + '.json.tmp'
    json.dump(state, open(tmp, 'w'), indent=0)
    os.replace(tmp, OUT + '.json')


BANDW = Fr(os.environ.get('QX_BAND', '25/10000'))      # largest engine band width (in D, beyond D -+ b r_max)


def find_engine(state, D):
    lo = D - Q.BFR * RFR; hi = D + Q.BFR * RFR
    for k, e in enumerate(state['engines']):
        if (e['ok'] and Fr(e['Dhi']) - Fr(e['Dlo']) <= BANDW * Fr(11, 10) + 2 * Q.BFR * RFR and Fr(e['Dlo']) <= lo and Fr(e['Dhi']) >= hi and e['A0max'] >= A0need(D)
                and e['env']['gt'][1] >= Q.fup(Q.BFR * MFR) and e['env']['gt'][0] >= Q.fup(BETA / KAPPA * RFR)):
            return k
    return None


GLUEBALL = os.environ.get('QX_GLUEBALL', '0') == '1'
GBGRID = [Fr(k, 1000000) for k in range(2, 61)]


def glueball(Dp, EN):
    """QX.md Lemma GB: a ball of radius rho' around the linear point psibar p, psibar = psi(Dp), at the single parameter
    q_bar = q(Dp) (an interval enclosure of width ~1e-40, treated by QM Lemma DEF's |q - q_bar| Dq term): the same rows as
    a chain ball (QM.md section 5) with r = rho'.  Returns the smallest rho' on GBGRID with theta' rho' + eta' <= rho',
    S2' <= M and the caps, or None."""
    bp = base(Dp); cJ = 1 - bp['Dv']; psi = bp['psi']; cabs = bk * psi
    rgm = X(GBGRID[-1])
    d0top = float(bp['d0max']) + float(U(a * rgm / cJ)) * (1 + 1e-9) + 1e-12
    if not (EN['band'][0] <= float(L(bp['Dv'] - b * rgm)) and EN['band'][1] >= float(U(bp['Dv'] + b * rgm))
            and EN['A0max'] >= float(U(cJ * X(bp['d0max']) + a * rgm))):
        return None
    B2 = qx_b2.b2_data(Dp, qm_b2.default_edges(d0top, 40), 2e-3, lambda *x: None)
    Dall = qm_b2.rows_upto(B2, d0top)
    RmT = qm_b2.rows_upto(B2, float(bp['d0max']))['RmT']
    up = lambda x: H.up_str('%.15e' % x)
    N1ref, N2, N3 = up(Dall['N1']), up(Dall['N2']), up(Dall['N3'])
    eta0 = (1 - bp['q']) * be * rho * psi * up(RmT)
    Dq = (bp['psic'] - bp['psiu']) + be * rho * psi * up(RmT)
    Qj = iv.mpf([L(bp['q']), U(bp['q'])])
    eta_Q = eta0 + iv.mpf(U(bp['q']) - L(bp['q'])) * Dq
    sp = EN['sup']
    TV0 = iv.mpf(sp['std']['TV0']); TV1 = iv.mpf(sp['std']['TV1']); TV2 = iv.mpf(sp['mix2']['TV2']); TV1gt = iv.mpf(sp['gt']['TV1'])
    capG0 = (1 + sig * ka - be * rho) * psi / (1 + sig * ka + be * rho)
    capNL = iv.mpf(min(L(X(Q.PSIS) - psi), L(psi)))
    for rjf in GBGRID:
        rj = X(rjf)
        Bd = Band(bp['Dv'] - b * rj, bp['Dv'] + b * rj)
        T = TZ3(Bd, bk * rho ** 2 * c.CW * M, iv.mpf(0))
        eg = bk * rj; bM = b * M; Z = iv.mpf(0); one = (iv.mpf(1), Z, Z)
        V = lambda Ei, Ej, _T=T: ka * _T.D2(Ei, Ej)
        NtzU = be * rho * T.Ttz + rho * (cabs * V((a, b, Z), one) + V((a, b, Z), (eg, bM, Z)))
        S2tzU = rho ** 2 * (be * T.Ttz * M + cabs ** 2 * V(one, one) + 2 * cabs * V(one, (eg, bM, Z)) + V((eg, bM, Z), (eg, bM, Z)))
        Tan = iv.mpf(min(U(N1ref + rj * TV1), U(TV0)))
        def e1(A, Bv, _N3=N3, _N2=N2, _TV2=TV2, _cJ=cJ, _r=rj):
            return (A * _N3 + Bv * _N2) / _cJ + a * _r * _TV2 * A
        NanU = be * rho * Tan + rho * ka * cabs * e1(a, b) + rho * ka * TV1 * eg
        S2anU = rho ** 2 * (be * Tan * M + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, bM) + TV1gt * eg))
        NU = imax(NtzU, NanU); S2U = imax(S2tzU, S2anU)
        th = NU + Qj * (c.Nc - NU)
        s2 = S2U + Qj * (c.Nc2 * M - S2U)
        lhs = th * rj + eta_Q
        if U(th) < 1 and U(lhs) <= L(rj) and U(s2) <= L(M) and U(rj) < L(capNL) and U(rj) < L(capG0):
            return dict(r=str(rjf), theta=fu(U(th)), lhs=fu(U(lhs)), s2=fu(U(s2)), eta=fu(U(eta_Q)), RmT=RmT, ok=True)
    return None


def ball(Dm, D, Dp, EN, glue_in):
    """certify ball with half points Dm < Dp and base D in between, using engine EN; glue_in = rhobar of the previous
    ball (Fraction) or None.  Defect on Q_j (QX.md Lemma DEF'): max(h1 Dq + eta_j, h2 Dq, eta_j), h1 = q_j - q(Dm),
    h2 = q(Dp) - q_j."""
    bj = base(D); bm = base(Dm); bp = base(Dp)
    cJ = 1 - bj['Dv']; psi = bj['psi']; cabs = bk * psi
    d0top = float(bj['d0max']) + float(U(a * r / cJ)) * (1 + 1e-9) + 1e-12
    B2 = qx_b2.b2_data(D, qm_b2.default_edges(d0top, 40), 2e-3, lambda *x: None)
    Dall = qm_b2.rows_upto(B2, d0top)
    RmT = qm_b2.rows_upto(B2, float(bj['d0max']))['RmT']
    up = lambda x: H.up_str('%.15e' % x)
    N1ref, N2, N3 = up(Dall['N1']), up(Dall['N2']), up(Dall['N3'])
    RmTi = up(RmT)
    eta_j = (1 - bj['q']) * be * rho * psi * RmTi
    Dq = (bj['psic'] - bj['psiu']) + be * rho * psi * RmTi
    # midpoint glue data at the upper half point
    RmTp = qx_core.rmt_only(Dp, float(bp['d0max']))
    etabar = (1 - bp['q']) * be * rho * bp['psi'] * up(RmTp)
    GB = glueball(Dp, EN) if GLUEBALL else None
    sp = EN['sup']
    TV0 = iv.mpf(sp['std']['TV0']); TV1 = iv.mpf(sp['std']['TV1']); TV2 = iv.mpf(sp['mix2']['TV2']); TV1gt = iv.mpf(sp['gt']['TV1'])
    assert EN['A0max'] >= float(U(cJ * X(bj['d0max']) + a * r))
    assert EN['env']['gt'][0] >= float(U(bk * r)) and EN['env']['gt'][1] >= float(U(b * M))
    Qj = iv.mpf([L(bm['q']), U(bp['q'])])
    h1 = iv.mpf(U(bj['q'] - bm['q'])); h2 = iv.mpf(U(bp['q'] - bj['q']))
    assert L(h1) > 0 and L(h2) > 0
    eta_Q = imax(h1 * Dq + eta_j, h2 * Dq, eta_j)
    capG0 = (1 + sig * ka - be * rho) * psi / (1 + sig * ka + be * rho)
    capNL = iv.mpf(min(L(X(Q.PSIS) - psi), L(psi)))
    dpsi_p = abs(Q.psi_of_D(Dp) - Q.psi_of_D(D)); dpsi_m = abs(Q.psi_of_D(Dm) - Q.psi_of_D(D))
    best = None
    for rjf in RGRID:
        rj = X(rjf)
        Bd = Band(bj['Dv'] - b * rj, bj['Dv'] + b * rj)
        T = TZ3(Bd, bk * rho ** 2 * c.CW * M, iv.mpf(0))
        eg = bk * rj; bM = b * M; Z = iv.mpf(0); one = (iv.mpf(1), Z, Z)
        V = lambda Ei, Ej, _T=T: ka * _T.D2(Ei, Ej)
        NtzU = be * rho * T.Ttz + rho * (cabs * V((a, b, Z), one) + V((a, b, Z), (eg, bM, Z)))
        S2tzU = rho ** 2 * (be * T.Ttz * M + cabs ** 2 * V(one, one) + 2 * cabs * V(one, (eg, bM, Z)) + V((eg, bM, Z), (eg, bM, Z)))
        assert EN['band'][0] <= float(L(bj['Dv'] - b * rj)) and EN['band'][1] >= float(U(bj['Dv'] + b * rj))
        Tan = iv.mpf(min(U(N1ref + rj * TV1), U(TV0)))
        def e1(A, Bv, _N3=N3, _N2=N2, _TV2=TV2, _cJ=cJ, _r=rj):
            return (A * _N3 + Bv * _N2) / _cJ + a * _r * _TV2 * A
        NanU = be * rho * Tan + rho * ka * cabs * e1(a, b) + rho * ka * TV1 * eg
        S2anU = rho ** 2 * (be * Tan * M + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, bM) + TV1gt * eg))
        NU = imax(NtzU, NanU); S2U = imax(S2tzU, S2anU)
        th = NU + Qj * (c.Nc - NU)
        s2 = S2U + Qj * (c.Nc2 * M - S2U)
        lhs = th * rj + eta_Q
        thU = U(th)
        rhobar = etabar / (1 - iv.mpf(thU)) if thU < 1 else iv.mpf(1)
        if GB is not None and X(Fr(GB['r'])) < iv.mpf(U(rhobar)):
            rhobar = X(Fr(GB['r']))                      # Lemma GB: glue through the small ball at psibar p
        g_out = U(rhobar) + mp.mpf(dpsi_p.numerator) / dpsi_p.denominator * (1 + mp.mpf('1e-30'))
        g_in = (mp.mpf(glue_in.numerator) / glue_in.denominator + mp.mpf(dpsi_m.numerator) / dpsi_m.denominator) * (1 + mp.mpf('1e-30')) if glue_in is not None else mp.mpf(0)
        ok = (thU < 1 and U(lhs) <= L(rj) and U(s2) <= L(M) and U(rj) < L(capNL) and U(rj) < L(capG0)
              and g_out <= L(rj) and g_in <= L(rj))
        hmax = (2 * (1 - th) * rj - eta_j) / Dq          # largest feasible total q-width h1 + h2 at this r
        cand = dict(rj=rjf, ok=ok, th=th, lhs=lhs, s2=s2, NtzU=NtzU, NanU=NanU, hmax=hmax, rhobar=rhobar, g_out=g_out, g_in=g_in)
        if best is None or (ok, L(hmax)) > (best['ok'], L(best['hmax'])):
            best = cand
    B_ = best
    res = dict(Dm=str(Dm), D=str(D), Dp=str(Dp), psim=str(Q.psi_of_D(Dm)), psi=str(Q.psi_of_D(D)), psip=str(Q.psi_of_D(Dp)),
               qm=[fd(L(bm['q'])), fu(U(bm['q']))], q=[fd(L(bj['q'])), fu(U(bj['q']))],
               qp=[fd(L(bp['q'])), fu(U(bp['q']))], d0max=float(bj['d0max']), RmT=RmT, RmTp=RmTp,
               r=str(B_['rj']), M=str(MFR), theta=fu(U(B_['th'])), eta=fu(U(eta_j)), h1=fu(U(h1)), h2=fu(U(h2)), Dq=fu(U(Dq)),
               etaQ=fu(U(eta_Q)),
               lhs=fu(U(B_['lhs'])), s2=fu(U(B_['s2'])), NtzU=fu(U(B_['NtzU'])), NanU=fu(U(B_['NanU'])),
               hmax=fd(L(B_['hmax'])), etabar=fu(U(etabar)), rhobar=fu(U(B_['rhobar'])), glue_out=fu(B_['g_out']),
               glue_in=fu(B_['g_in']) if glue_in is not None else None, ok=bool(B_['ok']), gb=GB)
    return res


def main():
    if os.path.exists(OUT + '.json'):
        state = json.load(open(OUT + '.json'))
        assert Fr(state['Elo']) == ELO, 'state file belongs to another interval'
        if Fr(state['Ehi']) != EHI:              # re-balancing between parallel runs: move the end half point
            lastDp = Fr(state['balls'][-1]['Dp']) if state['balls'] else ELO
            assert EHI > lastDp, 'new end must lie beyond the last certified ball'
            pr('[rebalance] end half point %s -> %s (last certified half point %s)' % (state['Ehi'], EHI, lastDp))
            state['Ehi'] = str(EHI); state['done'] = False; save(state)
        pr('[resume] %s: %d balls, %d engine bands on disk' % (TAG, len(state['balls']), len(state['engines'])))
    else:
        state = dict(Elo=str(ELO), Ehi=str(EHI), rmax=str(RFR), M=str(MFR), balls=[], engines=[], done=False)
        pr('qx_chain %s: half points [%s, %s] = [%.10f, %.10f], dD0 = %s, r_j <= %s on a grid, M = %s'
           % (TAG, ELO, EHI, float(ELO), float(EHI), DD0, RFR, MFR))
    balls = state['balls']
    if state.get('done'):
        pr('[done] already complete'); return
    while True:
        if time.time() - t0 > TMAX:
            pr('[pause] time limit %.0fs reached after %d balls; rerun to resume' % (TMAX, len(balls))); break
        if balls and not balls[-1]['ok']:
            pr('[stop] last ball not certified'); break
        Dm = Fr(balls[-1]['Dp']) if balls else ELO
        if Dm >= EHI:
            state['done'] = True; save(state); break
        glue_in = Fr(balls[-1]['rhobar']) if balls else None
        if balls:
            prev = balls[-1]
            slope = (Fr(prev['qp'][0]) - Fr(prev['qm'][0])) / (Fr(prev['Dp']) - Fr(prev['Dm']))
            W = min(Fr(prev['hmax']) * Fr(955, 1000) / slope, (Fr(prev['Dp']) - Fr(prev['Dm'])) * Fr(115, 100))
            e = Fr(prev['eta']) / Fr(prev['Dq']) / slope
        else:
            W = DD0; e = Fr(0)
        tries = 0
        while True:
            rem = EHI - Dm
            if rem <= W * Fr(105, 100):
                Dp = EHI; Wt = rem
            elif rem < 2 * W * Fr(105, 100):
                Wt = rem / 2; Dp = Fr(math.floor((Dm + Wt) * DEN), DEN)
            else:
                Wt = W; Dp = Fr(math.floor((Dm + W) * DEN), DEN)
            ee = min(e, (Dp - Dm) * Fr(9, 10))
            D = Fr(math.floor((Dm + (Dp - Dm - ee) / 2) * 2 * DEN), 2 * DEN)
            assert Dm < D < Dp
            k = find_engine(state, D)
            if k is None:
                Wb = min(BANDW, max(Fr(25, 10000), 16 * W))
                Elo_ = max(D - Q.BFR * RFR - W / 2, Dm - Q.BFR * RFR); Ehi_ = max(min(D + Wb, EHI), D) + Q.BFR * RFR
                te = time.time()
                EN = engine(Elo_, Ehi_)
                state['engines'].append(EN); save(state); k = len(state['engines']) - 1
                pr(' engine #%d on band [%.10f, %.10f], A0 <= %.4e (%d cells, l* = %.5f): ok %s ; TV0 %.6g TV1 %.6g TV2mix2 %.6g TV1gt %.6g [%.0fs, total %.0fs]'
                   % (k, EN['band'][0], EN['band'][1], EN['A0max'], EN['ncells'], EN['lstar'], EN['ok'], EN['sup']['std']['TV0'],
                      EN['sup']['std']['TV1'], EN['sup']['mix2']['TV2'], EN['sup']['gt']['TV1'], time.time() - te, time.time() - t0))
                if not EN['ok']:
                    pr('[stop] engine not ok'); return
            EN = state['engines'][k]
            tb = time.time()
            res = ball(Dm, D, Dp, EN, glue_in)
            res['engine'] = k
            pr('  ball %3d D=[%s, %s, %s] q in [%.10f, %.10f] d0max=%.4f RmT<=%.2e eta<=%.2e etabar<=%.2e | r=%.1e Ntz %.6f Nan %.6f theta %.6f'
               ' | lhs %.6e, S2 %.5f | h1+h2=%.3e (max %.3e) glue in %s out %.3e | %s [%.0fs, total %.0fs]'
               % (len(balls) + 1, res['Dm'], res['D'], res['Dp'], res['qm'][0], res['qp'][1], res['d0max'], res['RmT'], res['eta'],
                  res['etabar'], float(Fr(res['r'])), res['NtzU'], res['NanU'], res['theta'], res['lhs'], res['s2'], res['h1'] + res['h2'],
                  res['hmax'], ('%.3e' % res['glue_in']) if res['glue_in'] is not None else '-', res['glue_out'],
                  'ok' if res['ok'] else 'FAIL', time.time() - tb, time.time() - t0))
            if res['ok'] or tries >= 5:
                break
            tries += 1
            slope = (Fr(res['qp'][0]) - Fr(res['qm'][0])) / (Fr(res['Dp']) - Fr(res['Dm']))
            W = min(Wt * Fr(9, 10), max(Fr(res['hmax']), Fr(0)) * Fr(97, 100) / slope)
            e = Fr(res['eta']) / Fr(res['Dq']) / slope
            pr('   retry %d with width %.3e' % (tries, float(W)))
            if W <= 0:
                break
        balls.append(res); save(state)
        if not res['ok']:
            pr('[stop] ball not certified after retries'); break
    nb = len(balls)
    if nb:
        pr('[status] %s: %d balls, D in [%s, %s], q in [%.10f, %.10f], all ok %s, done %s [%.0fs]'
           % (TAG, nb, balls[0]['Dm'], balls[-1]['Dp'], balls[0]['qm'][0], balls[-1]['qp'][1], all(x['ok'] for x in balls),
              state.get('done', False), time.time() - t0))


if __name__ == '__main__':
    main()
