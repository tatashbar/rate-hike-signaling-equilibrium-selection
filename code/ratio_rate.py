# Inflation response at q_M relative to q=0, per unit of the shock and per unit of the rate.
# Per unit of the rate the response is (D-u)/c with c=u+C, C=s(A-1), A=1+rho*chi+sigma*rho*psi,
# psi=kappa(D/s-1)/(beta rho), chi=psi(1-beta rho)/kappa (Proposition F(c)).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling import of closed_forms.py also under python3 -I
from mpmath import mpf
from closed_forms import qM, u_conv, beta, kappa, sigma
def per_rate(s, rho, a):
    DM, _ = qM(s, rho, a)
    def resp(D):
        u = u_conv(D, a); psi = kappa*(D/s-1)/(beta*rho); chi = psi*(1-beta*rho)/kappa
        A = 1+rho*chi+sigma*rho*psi; C = s*(A-1); return (D-u), (D-u)/(u+C)
    r0, r1 = resp(s), resp(DM)
    return r1[0]/r0[0], r1[1]/r0[1]
print('s    rho  a    per shock  per rate')
for s, rho in [('0.5','0.5'),('0.8','0.5'),('0.5','0.8'),('0.8','0.8'),('0.95','0.5')]:
    for a in ['1','10']:
        x, y = per_rate(mpf(s), mpf(rho), mpf(a))
        print(f'{s:4} {rho:4} {a:3}  {float(x):.3f}      {float(y):.3f}')
