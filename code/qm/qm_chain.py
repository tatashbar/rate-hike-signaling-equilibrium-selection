"""qm_chain <Dstart> <dD> <nsteps> [chunk] [tag]: continuation steps along the conventional branch (QM.md section 5).

Base points (exact Fractions): D_j = Dstart + j dD (j = 0..nsteps; j = 0 is the previous base), Pi_j = psi_j p, psi_j = kappa (D_j - s)/(beta rho s),
psi_u,j = beta rho lambda*(D_j) psi_j, psi_c,j = (1+beta+sigma kappa) rho psi_j - beta rho^2 psi_j + kappa,
q_j = (psi_j - psi_u,j)/(psi_c,j - psi_u,j)  (so q_0 = q_M).  For each step j >= 1, on the ball
B_j = {||P - Pi_j||_X <= r_j, ||P''|| <= M} (M = 3/500; r_j <= r_max = 1/10000 chosen per step on a grid, the
engine and BOUND2 data being run for r_max: every row is monotone in the envelope, so they bound the r_j rows) and
Q_j = [q_{j-1}, q_j]:
  * defect (QM.md Lemma DEF): S_q(Pi_j)' - psi_j = 0 at through-zero priors of Pi_j (q = q_j), and
    (1 - q_j) beta rho psi_j (T(d0) - R) at anchored priors, 0 <= R - T(d0) <= RmT (qm_b2), d0 <= d0max_j = k_j Pbar - 1;
    eta(q) <= eta_j + (q_j - q) Dq_j, eta_j = (1 - q_j) beta rho psi_j RmT, Dq_j = (psi_c,j - psi_u,j) + beta rho psi_j RmT.
  * rows: through-zero (TZ1'/TZ3 on D_j -+ b r, |c| = (beta/kappa) psi_j) and anchored (Lemma REF with the linear
    reference of slope 1 - D_j through the same anchor value, d0 <= d0max_j + a r/(1 - D_j); BOUND2 data at D_j from
    qm_b2.b2_data; engine sups on a band containing D_j -+ b r for a chunk of steps, A0 <= (1-D_j) d0max_j + a r).
  * tests: theta(Q_j) < 1, theta r + eta_j + (q_j - q_{j-1}) Dq_j <= r, S2(Q_j) <= M, caps (NL, G'>0).
  * stored for gluing (qm_glue.py): theta_j, eta_j, psi_j.
Writes qm_chain_<tag>.json / .out.  Runs with python3 -I from any folder.
"""
import os, sys, time, json
import warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(1, os.path.join(HERE, '..', 'gapeq'))
sys.dont_write_bytecode = True
import mpmath as mp
from mpmath import iv
from fractions import Fraction as Fr
DS = Fr(sys.argv[1]); DD = Fr(sys.argv[2]); nst = int(sys.argv[3]); CH = int(sys.argv[4]) if len(sys.argv) > 4 else 8
TAG = sys.argv[5] if len(sys.argv) > 5 else sys.argv[1].replace('/', '_')
_argv = sys.argv; sys.argv = [sys.argv[0]]
import hp_common as H
from hp_common import X, U, L, nf, nl, imax, Band, TZ3, lamstar
import qm_core as Q
import qm_b2
from l4_b3_core import Envelope, anchored_cell, u_
from l4_b2_core import BETA, KAPPA, SIGMA, RHO, S_, PBAR
sys.argv = _argv
LOG = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
c = H.load('0.4')
be, ka, rho, s_, sig, bk, a, b = c.be, c.ka, c.rho, c.s_, c.sig, c.bk, c.a, c.b
RFR = Fr(1, 10000); MFR = Fr(3, 500)
r = X(RFR); M = X(MFR)
RGRID = [Fr(k, 1000000) for k in range(20, 101, 2)]
OUT = os.path.join(HERE, 'qm_chain_%s' % TAG)


def Dj(j): return DS + j * DD
def base(j):
    D = Dj(j); psi = X(Q.psi_of_D(D)); Dv = X(D)
    R = lamstar(Dv); psiu = be * rho * R * psi
    psic = c.A1c * rho * psi - be * rho ** 2 * psi + ka
    qj = (psi - psiu) / (psic - psiu)
    d0m = Fr(4, 5) * Q.k_of_D(D) - 1
    return dict(D=D, Dv=Dv, psi=psi, psiu=psiu, psic=psic, q=qj, d0max=d0m)


def engine(js):
    """sups of the engine on a band containing D_j -+ b r for all j in js; A0 in (0, max_j (1-D_j) d0max_j + a r]."""
    Dlo = Dj(js[0]) - Q.BFR * RFR; Dhi = Dj(js[-1]) + Q.BFR * RFR
    B = Q.QBall(Dlo, Dhi, (Dlo + Dhi) / 2); E = Envelope(B, B.SC); ls = Q.best_lstar(B)
    A0max = u_(max(Q.fup((1 - Dj(j)) * (Fr(4, 5) * Q.k_of_D(Dj(j)) - 1) + Q.AFR * RFR) for j in js) * (1 + 1e-12))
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
    return dict(sup=sup, ok=ok, band=(B.Dm, B.Dp), A0max=A0max, lstar=ls, ncells=len(cells), env=env)


def step(j, EN, prev):
    bj = base(j); D = bj['D']; cJ = 1 - bj['Dv']; psi = bj['psi']; cabs = bk * psi
    d0top = float(bj['d0max']) + float(U(a * r / cJ)) * (1 + 1e-9) + 1e-12      # r = r_max: covers every r_j <= r_max
    B2 = qm_b2.b2_data(D, qm_b2.default_edges(d0top, 40), 2e-3, lambda *x: None)
    Dall = qm_b2.rows_upto(B2, d0top)
    RmT = qm_b2.rows_upto(B2, float(bj['d0max']))['RmT'] if bj['d0max'] > 0 else 0.0
    up = lambda x: H.up_str('%.15e' % x)
    N1ref, N2, N3 = up(Dall['N1']), up(Dall['N2']), up(Dall['N3'])
    RmTi = up(RmT) if RmT > 0 else iv.mpf(0)
    eta_j = (1 - bj['q']) * be * rho * psi * RmTi
    Dq = (bj['psic'] - bj['psiu']) + be * rho * psi * RmTi
    sp = EN['sup']
    TV0 = iv.mpf(sp['std']['TV0']); TV1 = iv.mpf(sp['std']['TV1']); TV2 = iv.mpf(sp['mix2']['TV2']); TV1gt = iv.mpf(sp['gt']['TV1'])
    assert EN['A0max'] >= float(U(cJ * X(bj['d0max']) + a * r))
    assert EN['env']['gt'][0] >= float(U(bk * r)) and EN['env']['gt'][1] >= float(U(b * M))
    Qj = iv.mpf([L(prev['q']), U(bj['q'])])
    hq = iv.mpf(U(bj['q'] - prev['q']))
    capG0 = (1 + sig * ka - be * rho) * psi / (1 + sig * ka + be * rho)
    capNL = iv.mpf(min(L(X(Q.PSIS) - psi), L(psi)))
    best = None
    for rjf in RGRID:
        rj = X(rjf)
        # through-zero rows on D_j -+ b r_j
        Bd = Band(bj['Dv'] - b * rj, bj['Dv'] + b * rj)
        T = TZ3(Bd, bk * rho ** 2 * c.CW * M, iv.mpf(0))
        eg = bk * rj; bM = b * M; Z = iv.mpf(0); one = (iv.mpf(1), Z, Z)
        V = lambda Ei, Ej, _T=T: ka * _T.D2(Ei, Ej)
        NtzU = be * rho * T.Ttz + rho * (cabs * V((a, b, Z), one) + V((a, b, Z), (eg, bM, Z)))
        S2tzU = rho ** 2 * (be * T.Ttz * M + cabs ** 2 * V(one, one) + 2 * cabs * V(one, (eg, bM, Z)) + V((eg, bM, Z), (eg, bM, Z)))
        assert EN['band'][0] <= float(L(bj['Dv'] - b * rj)) and EN['band'][1] >= float(U(bj['Dv'] + b * rj))
        # anchored rows (Lemma REF, virtual/linear reference of slope 1 - D_j); closures bind by value
        Tan = iv.mpf(min(U(N1ref + rj * TV1), U(TV0)))
        def e1(A, Bv, _N3=N3, _N2=N2, _TV2=TV2, _cJ=cJ, _r=rj):
            return (A * _N3 + Bv * _N2) / _cJ + a * _r * _TV2 * A
        NanU = be * rho * Tan + rho * ka * cabs * e1(a, b) + rho * ka * TV1 * eg
        S2anU = rho ** 2 * (be * Tan * M + ka * (cabs ** 2 * e1(1, 0) + 2 * cabs * e1(eg, bM) + TV1gt * eg))
        NU = imax(NtzU, NanU); S2U = imax(S2tzU, S2anU)
        th = NU + Qj * (c.Nc - NU)
        s2 = S2U + Qj * (c.Nc2 * M - S2U)
        lhs = th * rj + eta_j + hq * Dq
        ok = U(th) < 1 and U(lhs) <= L(rj) and U(s2) <= L(M) and U(rj) < L(capNL) and U(rj) < L(capG0) and L(hq) > 0
        hmax = ((1 - th) * rj - eta_j) / Dq
        cand = dict(rj=rjf, ok=ok, th=th, lhs=lhs, s2=s2, NtzU=NtzU, NanU=NanU, hmax=hmax)
        if best is None or (ok, L(hmax)) > (best['ok'], L(best['hmax'])):
            best = cand
    B_ = best; ok = B_['ok']
    pr('  j=%3d D=%s q_j=%.10f Q=[%.10f, %.10f] d0max=%.4f RmT<=%.2e eta_j<=%.2e | r_j=%.0e N_tz^U %s N_an^U %s theta %s'
       ' | theta r+eta <= %.6e <= r_j, S2 <= %s | h=%.3e (max %.3e) %s [%.0fs]'
       % (j, D, float(mp.mpf(bj['q'].a)), float(L(Qj)), float(U(Qj)), float(bj['d0max']), RmT, float(U(eta_j)),
          float(B_['rj']), nf(B_['NtzU'], 6), nf(B_['NanU'], 6), nf(B_['th'], 6), float(U(B_['lhs'])), nf(B_['s2'], 5),
          float(U(hq)), float(L(B_['hmax'])), 'ok' if ok else 'FAIL', time.time() - t0))
    return dict(j=j, D=str(D), Dprev=str(prev['D']), q=[float(L(bj['q'])), float(U(bj['q']))],
                qprev=[float(L(prev['q'])), float(U(prev['q']))], r=str(B_['rj']), M=str(MFR),
                psi=str(Q.psi_of_D(D)), theta=float(U(B_['th'])), eta=float(U(eta_j)), lhs=float(U(B_['lhs'])),
                s2=float(U(B_['s2'])), NtzU=float(U(B_['NtzU'])), NanU=float(U(B_['NanU'])), ok=bool(ok))


pr('qm_chain Dstart = %s, dD = %s, steps 1..%d: r_j <= r_max = %s on a grid, M = %s, engine chunk %d' % (DS, DD, nst, RFR, MFR, CH))
steps = []; okall = True
js = list(range(1, nst + 1))
for k in range(0, len(js), CH):
    ch = js[k:k + CH]
    EN = engine(ch)
    pr(' engine on band [%.10f, %.10f], A0 <= %.4e (%d cells, l* = %.5f): ok %s ; TV0 %.6g TV1 %.6g TV2mix2 %.6g TV1gt %.6g [%.0fs]'
       % (EN['band'][0], EN['band'][1], EN['A0max'], EN['ncells'], EN['lstar'], EN['ok'], EN['sup']['std']['TV0'],
          EN['sup']['std']['TV1'], EN['sup']['mix2']['TV2'], EN['sup']['gt']['TV1'], time.time() - t0))
    okall = okall and EN['ok']
    for j in ch:
        st = step(j, EN, base(j - 1)); st['engine_ok'] = EN['ok']; st['engine'] = dict(band=EN['band'], A0max=EN['A0max'], sup=EN['sup'])
        steps.append(st); okall = okall and st['ok']
pr('[verdict] D in [%s, %s]: all %d steps certified: %s ; q in [%.10f, %.10f] ; %.0fs' % (DS, Dj(nst), nst, okall, steps[0]['qprev'][0], steps[-1]['q'][1], time.time() - t0))
json.dump(dict(Dstart=str(DS), dD=str(DD), n=nst, rmax=str(RFR), M=str(MFR), ok=okall, steps=steps), open(OUT + '.json', 'w'), indent=0)
open(OUT + '.out', 'w').write('\n'.join(LOG) + '\n')
