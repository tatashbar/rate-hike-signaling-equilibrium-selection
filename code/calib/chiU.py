"""chi_U and C_U = s(A_U-1) at the first zero, Markov floor risk. Run: python3 -I chiU.py > chiU.out"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from markov import first_zero, cstate, qCbar, Mmat
from closed_forms import qM, beta, kappa, sigma
from mpmath import mpf, mp
mp.dps = 20
qU = mpf(2)/99
for rho in (mpf('0.5'), mpf('0.7'), mpf('0.8')):
    for s in (mpf('0.07'), mpf('0.2'), mpf(1)/3):
        DM, _ = qM(s, rho, 1)
        for qC in (qU, mpf('0.5'), mpf('0.75'), mpf(34)/36):
            if qC >= qCbar(rho): print('rho=%s s=%.3f qC=%.4f: beyond qC_bar' % (rho, s, qC)); continue
            D = first_zero(s, rho, 1, qU, qC, n=1500)
            if D is None: print('rho=%s s=%.3f qC=%.4f: no zero' % (rho, s, qC)); continue
            psiU, psi_u, chi_u, psi_c, chi_c, XC = cstate(D, s, rho, 1, qC)
            chiU = qU*chi_c + (1-qU)*chi_u
            AU = 1 + rho*chiU + sigma*rho*psiU; CU = s*(AU-1)
            print('rho=%s s=%.3f qC=%.4f: D=%.4f %s psiU=%.5f psiC=%.4f chiU=%+.5f C_U=%+.5f' % (rho, s, qC, D, '<D_M' if D < DM else '>=D_M', psiU, XC[0], chiU, CU))
