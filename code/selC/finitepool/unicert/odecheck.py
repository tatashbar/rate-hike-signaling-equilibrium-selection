"""Cross-check: the closed-form branch against a direct ODE solve of w' = D(Dz-w)/((D+a)z-(1+a)w) (y=1/5, h=1/20)."""
import numpy as np
from scipy.integrate import solve_ivp
D, a = 17/24, 4.0
psi = 0.1*(D/0.5-1)/(0.99*0.5); chi = psi*(1-0.99*0.5)/0.1; C = 0.25*(chi+psi); B = D+C
sq = np.sqrt(a*(a+4*D*(1-D))); um = ((2*D+a)-sq)/(2*(1+a)); up = ((2*D+a)+sq)/(2*(1+a)); u0 = (D+a)/(1+a); K = a*(1-up)
y, h = 0.2, 0.05; z1, z2 = y*(1-h), y*(1+h)
A1 = -2*(D*y+a*z1); A0 = (D*y)**2+(a-K)*z1**2; wp = (-A1+np.sqrt(A1*A1-4*(1+a)*A0))/(2*(1+a))
U2 = (D*y-wp)**2+a*(z2-wp)**2; g = U2-((D-u0)*z2)**2-a*((1-u0)*z2)**2; wb = u0*z2+np.sqrt(g/(1+a)); vb = wb/z2
al = ((D+a)-(1+a)*um)/((1+a)*(um-up)); be = ((D+a)-(1+a)*up)/((1+a)*(up-um))
sol = solve_ivp(lambda z, w: D*(D*z-w)/((D+a)*z-(1+a)*w), (z2, 1.0), [wb], rtol=1e-12, atol=1e-14, dense_output=True)
err = 0
for v in np.linspace(vb, up+1e-6, 200):
    z = z2*np.exp(al*np.log((v-um)/(vb-um))+be*np.log((v-up)/(vb-up)))
    if z <= 1: err = max(err, abs(sol.sol(z)[0]-v*z))
print('max |w_ode - w_closed| =', err, ' w(1) ode =', sol.y[0, -1], ' u+ =', up)
