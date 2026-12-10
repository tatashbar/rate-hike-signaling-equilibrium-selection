"""Two-state Markov floor risk. qU = P(constrained next | unconstrained now), qC = P(constrained next | constrained now).
Run: python3 -I markov.py > markov.out
U-period forecasts use (psiU, chiU); C-period forecasts use (psiC, chiC).
psiU = qU*psi_c + (1-qU)*psi_u etc.; psi_u, chi_u as in Prop. reduction with psi -> psiU;
psi_c = kappa + (kappa*sigma*rho+beta*rho)*psiC + kappa*rho*chiC,  chi_c = 1 + sigma*rho*psiC + rho*chiC.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from closed_forms import u_conv, qM, beta, kappa, sigma, G0, G1
from mpmath import mp, mpf, matrix, lu_solve, findroot, det, eig
mp.dps = 30

def parts(D, s, rho, a):
    psiU = kappa*(D/s-1)/(beta*rho); u = u_conv(D, a)
    psi_u = beta*rho*psiU*(D-u)/(D-1); chi_u = (1-u)*beta*rho*psiU/(kappa*(D-1))
    return psiU, psi_u, chi_u

def Mmat(rho):
    return matrix([[beta*rho+kappa*sigma*rho, kappa*rho], [sigma*rho, rho]])

def cstate(D, s, rho, a, qC):
    psiU, psi_u, chi_u = parts(D, s, rho, a)
    M = Mmat(rho); b = matrix([kappa, 1]); y = matrix([psi_u, chi_u])
    XC = lu_solve(matrix([[1,0],[0,1]]) - qC*M, qC*b + (1-qC)*y)
    co = M*XC + b
    return psiU, psi_u, chi_u, co[0], co[1], XC

def GM(D, s, rho, a, qU, qC):
    psiU, psi_u, chi_u, psi_c, chi_c, XC = cstate(D, s, rho, a, qC)
    return psiU - qU*psi_c - (1-qU)*psi_u

def first_zero(s, rho, a, qU, qC, n=4000):
    top = 1-mpf('1e-9'); xs = [s+(top-s)*k/n for k in range(0, n+1)]
    v = [GM(x, s, rho, a, qU, qC) for x in xs]
    for k in range(n):
        if v[k]*v[k+1] <= 0 and v[k] != v[k+1]:
            return findroot(lambda D: GM(D, s, rho, a, qU, qC), (xs[k], xs[k+1]), solver='bisect')
    return None

def qCbar(rho):
    ev = eig(Mmat(rho))[0]; return 1/max(e.real for e in ev)

if __name__ == '__main__':
    # check: with qC = qU = q the first zero equals that of the i.i.d. function (1-q)G0+qG1
    import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import calib_iid
    for (s, rho, q) in [(mpf('0.2'), mpf('0.8'), mpf('0.1')), (mpf('0.5'), mpf('0.6'), mpf('0.3')), (mpf(1)/3, mpf('0.8'), mpf(2)/99)]:
        D1 = first_zero(s, rho, 1, q, q); D2 = calib_iid.zero(s, rho, 1, q)
        print('iid check s=%.3f rho=%s q=%.4f: Markov D=%s, iid D=%s, diff=%s' % (s, rho, q, mp.nstr(D1, 12), mp.nstr(D2, 12), mp.nstr(D1-D2, 3)))
    for rho in (mpf('0.5'), mpf('0.8'), mpf('0.9')):
        print('rho=%s: qC_bar = 1/lambda_max(M) = %.4f; det(I - 0.9444 M) = %+.5f' % (rho, qCbar(rho), det(matrix([[1,0],[0,1]]) - mpf(34)/36*Mmat(rho))))
    qU = mpf(2)/99
    for s in (mpf('0.07'), mpf('0.2'), mpf(1)/3):
        for rho in (mpf('0.8'),):
            DM, qm = qM(s, rho, 1); qb = qCbar(rho)
            print('\ns=%.3f rho=%s a=1 qU=%.4f D_M=%.4f qC_bar=%.4f' % (s, rho, qU, DM, qb))
            for qC in [qU, mpf('0.25'), mpf('0.5'), mpf('0.75'), mpf('0.85'), mpf('0.9'), mpf('0.91'), mpf('0.915')]:
                D = first_zero(s, rho, 1, qU, qC)
                if D is None:
                    print('  qC=%.4f: no zero on (s,1)' % qC); continue
                psiU, psi_u, chi_u, psi_c, chi_c, XC = cstate(D, s, rho, 1, qC)
                u = u_conv(D, 1)
                print('  qC=%.4f: D=%.4f (%s) u=%.4f psiU=%.5f psi_c=%.4f chi_c=%.4f psiC=%.4f chiC=%.4f' % (
                    qC, D, 'D<D_M' if D < DM else 'D>=D_M', u, psiU, psi_c, chi_c, XC[0], XC[1]))
    # monotonicity grid (skipped in output below if slow): d psi_c/d qC > 0 at fixed D?  check sign of (I-qC M)^{-1}(c_out - y_u)
    bad = 0; tot = 0
    for s in [mpf(k)/20 for k in range(1, 20)]:
        for rho in [mpf(k)/20 for k in range(2, 19)]:
            qb = qCbar(rho)
            for j in range(1, 20):
                D = s + (1-s)*mpf(j)/20
                for i in range(0, 20):
                    qC = min(qb, 1)*mpf(i)/20
                    psiU, psi_u, chi_u, psi_c, chi_c, XC = cstate(D, s, rho, 1, qC)
                    der = lu_solve(matrix([[1,0],[0,1]]) - qC*Mmat(rho), matrix([psi_c-psi_u, chi_c-chi_u]))
                    tot += 1
                    if der[0] <= 0: bad += 1
    print('\ngrid s,rho,D,qC<qC_bar (a=1): d psi_c/d qC <= 0 at %d of %d points' % (bad, tot))

    # q_C at which the first zero reaches D_M (qU = entry rate), and the data point qC = 34/36 across rho
    print()
    for s in (mpf('0.07'), mpf('0.2'), mpf(1)/3, mpf('0.5')):
        for rho in (mpf('0.8'),):
            DM, _ = qM(s, rho, 1)
            f = lambda qC: GM(DM, s, rho, 1, qU, qC)
            qCM = findroot(f, (mpf('0.02'), qCbar(rho)-mpf('1e-6')), solver='bisect')
            print('s=%.3f rho=%s: zero reaches D_M at qC=%.4f' % (s, rho, qCM))
    qCd = mpf(34)/36
    print('\ndata qU=2/99, qC=34/36, a=1:')
    for rho in [mpf(k)/20 for k in range(6, 18)]:
        row = []
        for s in (mpf('0.07'), mpf('0.2'), mpf(1)/3):
            DM, _ = qM(s, rho, 1)
            if qCd >= qCbar(rho): row.append('s=%.2f: qC>=qC_bar' % s); continue
            D = first_zero(s, rho, 1, qU, qCd)
            row.append('s=%.2f: %s' % (s, 'none' if D is None else ('D=%.4f %s' % (D, '<D_M' if D < DM else '>=D_M'))))
        print('rho=%.2f qC_bar=%.4f | %s' % (rho, qCbar(rho), ' | '.join(row)))
