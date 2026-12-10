"""Certify d/dD G(q_M, D_M) > 0 (mpmath.iv, 200 bits) at every point of the calibration grid with q_M finite.
By Prop. concave (strict concavity of G(q,.) on [s,1], dG/dq <= -kappa), this implies that G(q_M,.) < 0 on [s, D_M),
so q(D) < q_M on (s, D_M) and q_M^sharp = q_M there. Cross-check of the closed form against coverage.py's G (float)."""
import json, sys, itertools, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from mpmath import iv
iv.prec = 200
sys.dont_write_bytecode = True
src = open(os.path.join(HERE,'coverage.py')).read().split('def qstar')[0]
ns = {}; exec(src, ns); Gf = ns['G']
rows = json.load(open(os.path.join(HERE,'coverage.json')))
beta = iv.mpf('0.99')
def enc(s, rho, a, kap, sig):
    s, rho, a, kap, sig = map(iv.mpf, (s, rho, a, kap, sig))
    x = beta*rho; DM = 1-rho*(1-s); y = 1-DM
    S = iv.sqrt(a*a+4*a*y*(1-y)); E = 2*y+a+S
    phi = 2*y/E; dphi = 2*a/(S*E)
    W = 1-x*(1-phi); psi = kap*(DM-s)/(s*x); dpsi = kap/(s*x)
    K1 = (1-rho)*(1-x)-sig*kap*rho
    G0 = psi*W; G1 = psi*K1-kap
    return G0, G1, dpsi*W-psi*x*dphi, dpsi*K1, K1, DM
nfin = 0; ncert = 0; nK1neg = 0; nK1negfin = 0; worst = None; maxdiff = 0.0; undecided = 0
for r in rows:
    s, rho, a, k, sg = r['s'], r['rho'], r['a'], r['kappa'], r['sigma']
    G0, G1, dG0, dG1, K1, DM = enc(s, rho, a, k, sg)
    DMf = 1-rho*(1-s)
    for qv, Gi in ((0.0, G0), (1.0, G1)):
        maxdiff = max(maxdiff, abs(Gf(qv, DMf, s, k, sg, rho, a) - float(Gi.mid))/max(1e-30, abs(float(Gi.mid))))
    if K1.b < 0: nK1neg += 1
    if G1.b < 0:
        nfin += 1
        if K1.b < 0: nK1negfin += 1
        qM = G0/(G0-G1); d = (1-qM)*dG0+qM*dG1
        if d.a > 0:
            ncert += 1
            rel = float(d.a)
            if worst is None or rel < worst[0]: worst = (rel, s, rho, a, k, sg, float(qM.mid))
        else:
            print('NOT certified', s, rho, a, k, sg, d)
        if abs(float(qM.mid)-r['qM']) > 1e-6*max(1, r['qM']): print('qM mismatch', r['qM'], qM)
    elif G1.a < 0: undecided += 1
print('grid points:', len(rows), '| q_M finite (G1(D_M) < 0 certified):', nfin, '| sign of G1 undecided:', undecided)
print('K1 < 0 (certified) at', nK1neg, 'points;', nK1negfin, 'of them with finite q_M')
print('dG/dD(q_M, D_M) > 0 certified at', ncert, 'of', nfin, '; smallest lower bound', worst)
print('closed form vs coverage.py G at D_M: max rel diff %.2e' % maxdiff)
