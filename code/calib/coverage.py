"""Which literature parameter values do the paper's floor-risk results cover?
Formulas copied from the paper's code (split/code/project/r2_qcurve.py: G, qstar; r3_qM.py: qM; calib/calib.py: chi, A, B, C;
calib/markov.py: two-state Markov floor risk), with beta, kappa, sigma as arguments. Run: python3 -I coverage.py > coverage.out
Checks, per point (s, rho, kappa, sigma, a), beta = 0.99:
  q_M (Thm A3 threshold; q < q_M -> refined conventional linear-stage equilibrium), q* (Gaussian zero response), rho_bar;
  i.i.d. q = 0.020 (entry rate) and 0.265 (ELB share): covered by Thm A3 iff q < q_M;
  Markov (qU, qC) = (0.020, 0.944): zero of the Markov map below D_M with qC < qC_bar (Prop. markov(b) needs this and C_U > 0);
  at q = 0.020 on the branch: D, C, B, and condition (T0) of the iterated-D1 selection result (round8_selection/selection.tex).
"""
import numpy as np, itertools, json, sys
sys.dont_write_bytecode = True
b = 0.99
def u_conv(D, a): return ((2*D + a) + np.sqrt(a*(a + 4*D*(1 - D))))/(2*(1 + a))
def G(qv, D, s, k, sg, rho, a):
    u = u_conv(D, a); psi = k*(D/s - 1)/(b*rho)
    if abs(D - 1) < 1e-12: R, X = 1.0, 0.0
    else: R = (D - u)/(D - 1); X = (1 - u)*b*rho*psi/(k*(D - 1))
    return psi*(1-qv*rho) - ((1-qv*rho)*(qv*k*(1+sg*rho*psi) + qv*b*rho*psi + (1-qv)*b*rho*psi*R) + qv*k*rho*(qv*(1+sg*rho*psi) + (1-qv)*X))
def qstar(s, k, sg, rho): return (1-s)*(1-b*rho)/(rho*(s*b + (1-s)*(1-b*rho+sg*k)))
def qM(s, k, sg, rho, a):
    DM = 1 - rho*(1 - s); y = [G(x, DM, s, k, sg, rho, a) for x in (0., .5, 1.)]
    c2 = 2*(y[0]-2*y[1]+y[2]); c1 = y[2]-y[0]-c2; c0 = y[0]
    rs = sorted(r.real for r in np.roots([c2, c1, c0]) if abs(r.imag) < 1e-12 and r.real > 0)
    return (rs[0] if rs else np.inf), DM
def rhobar(s, k, sg):
    f = lambda r: (1-r)**2*(1-s)*(1-b*r) - r*(s*b + sg*k*(1-s)*(1-r))
    lo, hi = 1e-6, 1-1e-9
    for _ in range(200):
        m = (lo+hi)/2
        if f(m) > 0: lo = m
        else: hi = m
    return lo
def first_zero(f, lo, hi, n=4000):
    xs = np.linspace(lo, hi, n); v = np.array([f(x) for x in xs])
    idx = np.where(v[:-1]*v[1:] <= 0)[0]
    if len(idx) == 0: return None
    a_, b_ = xs[idx[0]], xs[idx[0]+1]
    for _ in range(80):
        m = (a_+b_)/2
        if f(a_)*f(m) <= 0: b_ = m
        else: a_ = m
    return (a_+b_)/2
def branch(s, k, sg, rho, a, q):
    D = s if q == 0 else first_zero(lambda D: G(q, D, s, k, sg, rho, a), s + 1e-9, 1 - 1e-9)
    if D is None: return None
    psi = k*(D/s - 1)/(b*rho); chi = psi*(1 - b*rho)/k; A = 1 + rho*chi + sg*rho*psi
    B = s*(A + b*rho*psi/k); C = s*(A - 1); u = u_conv(D, a); u0 = (D + a)/(1 + a)
    T0 = 2*B*u0 - (B**2 + a*C**2 + 2*a*C*(1 - u0))
    return dict(D=D, B=B, C=C, c=u + C, ratio=1 - B/(u + C), T0=T0)
def markov(s, k, sg, rho, a, qU, qC):
    M = np.array([[b*rho + k*sg*rho, k*rho], [sg*rho, rho]]); qCbar = 1/max(abs(np.linalg.eigvals(M)))
    if qC >= qCbar: return dict(qCbar=qCbar, D=None, ok=False)
    def GM(D):
        psiU = k*(D/s - 1)/(b*rho); u = u_conv(D, a)
        psi_u = b*rho*psiU*(D-u)/(D-1); chi_u = (1-u)*b*rho*psiU/(k*(D-1))
        XC = np.linalg.solve(np.eye(2) - qC*M, qC*np.array([k, 1.]) + (1-qC)*np.array([psi_u, chi_u]))
        co = M @ XC + np.array([k, 1.])
        return psiU - qU*co[0] - (1-qU)*psi_u
    D = first_zero(GM, s + 1e-9, 1 - 1e-6, 3000); DM = 1 - rho*(1 - s)
    return dict(qCbar=qCbar, D=D, ok=(D is not None and D < DM))
S = [0.07, 0.2, 1/3]
RHO = [0.35, 0.5, 0.63, 0.7, 0.8, 0.9, 0.95]
KAP = [0.003, 0.0062, 0.024, 0.1, 0.17]
SIG = [0.3, 0.5, 0.72, 1.0]
THETA = [6, 7.88, 9]                       # welfare-based a = 1/(kappa theta)
LAMQ = [0.0063, 0.031, 0.18]               # estimated quarterly output weights: 0.1/16, 0.5/16, 2.94/16 (and Ilbas 0.17)
rows = []
for s, rho, k, sg in itertools.product(S, RHO, KAP, SIG):
    avals = [('welfare', th, 1/(k*th)) for th in THETA] + [('estimated', lq, lq/k**2) for lq in LAMQ]
    for kind, par, a in avals:
        qm, DM = qM(s, k, sg, rho, a); qs = qstar(s, k, sg, rho)
        br = branch(s, k, sg, rho, a, 0.0202); mk = markov(s, k, sg, rho, a, 0.0202, 0.9444)
        rows.append(dict(s=s, rho=rho, kappa=k, sigma=sg, a_kind=kind, a_par=par, a=a, qM=qm, DM=DM, qstar=qs,
                         rhobar=rhobar(s, k, sg), cov002=bool(0.0202 < qm), cov265=bool(0.2647 < qm),
                         D=None if br is None else br['D'], C=None if br is None else br['C'], B=None if br is None else br['B'],
                         ratio=None if br is None else br['ratio'], T0=None if br is None else br['T0'],
                         markov_ok=mk['ok'], qCbar=mk['qCbar']))
json.dump(rows, open('coverage.json', 'w'), indent=0, default=float)
N = len(rows); f = lambda key, sub=rows: sum(r[key] for r in sub)
print('points:', N, '| a range %.3g to %.3g' % (min(r['a'] for r in rows), max(r['a'] for r in rows)))
print('Thm A3 covers q=0.020 at %d/%d, q=0.265 at %d/%d; Markov (0.020,0.944) inside model at %d/%d' % (f('cov002'), N, f('cov265'), N, f('markov_ok'), N))
print('T0 at q=0.020 holds at %d/%d (branch found at %d)' % (sum(1 for r in rows if r['T0'] is not None and r['T0'] > 0), N, sum(1 for r in rows if r['T0'] is not None)))
print('min C, max C at q=0.020: %.4g %.4g; max D/DM: %.3f' % (min(r['C'] for r in rows if r['C'] is not None), max(r['C'] for r in rows if r['C'] is not None),
      max(r['D']/r['DM'] for r in rows if r['D'] is not None)))
for key in ('rho', 'kappa', 'sigma', 's'):
    for v in sorted(set(r[key] for r in rows)):
        sub = [r for r in rows if r[key] == v]
        print('  %s=%-7.4g q=0.020: %3d/%d  q=0.265: %3d/%d  Markov: %3d/%d  rho<=rhobar: %3d/%d' % (key, v, f('cov002', sub), len(sub), f('cov265', sub), len(sub),
              f('markov_ok', sub), len(sub), sum(1 for r in sub if r['rho'] <= r['rhobar']), len(sub)))
for kind in ('welfare', 'estimated'):
    sub = [r for r in rows if r['a_kind'] == kind]
    print('  a %s: q=0.020 %d/%d, q=0.265 %d/%d, Markov %d/%d' % (kind, f('cov002', sub), len(sub), f('cov265', sub), len(sub), f('markov_ok', sub), len(sub)))
print('failures of q=0.020 coverage:', [(r['s'], r['rho'], r['kappa'], r['sigma'], round(r['a'], 2), round(r['qM'], 4)) for r in rows if not r['cov002']][:30])
