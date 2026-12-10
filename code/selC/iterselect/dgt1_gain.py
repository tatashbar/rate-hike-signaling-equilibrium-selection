import numpy as np
from scipy.integrate import solve_ivp
B,C,a=1.6,0.1,1.0; D=B-C; u0=(D+a)/(1+a)
# rho: smaller root of (B-rho)^2+a(1+C-rho)^2=a
A=1+a; Bq=-2*(B+a*(1+C)); Cq=B*B+a*(1+C)**2-a; rho=(-Bq-np.sqrt(Bq*Bq-4*A*Cq))/(2*A)
g=lambda w,z:[((D*z[0]-w)+a*(z[0]-w))/(D*(D*z[0]-w))]
ev=lambda w,z: (D*z[0]-w)+a*(z[0]-w); ev.terminal=True
s=solve_ivp(g,[rho-C,50],[1.0],events=ev,rtol=1e-12,atol=1e-14)
zR=s.y_events[0][0][0]; z2=1/zR
print('rho=%.6f c_FI=%.6f zR(1)=%.6f z2=%.6f'%(rho,C+u0,zR,z2))
print('gain of z2 at belief z2 as r->0: %.4f ; closed form z2^2(a-B^2-a(1+C)^2)=%.4f'%(a*z2**2-(B*z2)**2-a*((1+C)*z2)**2, z2**2*(a-B*B-a*(1+C)**2)))
for f_ in [0.5,0.9,1-1e-6]:
    r=f_*rho*z2; print(' r=%.6g of r(z2): gain %.3e'%(f_, a*z2**2-(B*z2-r)**2-a*((1+C)*z2-r)**2))
