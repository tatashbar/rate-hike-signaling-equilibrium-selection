# Round 1 checks for the canonical case C=0, 0<B<1 (exact where possible).
import sympy as sp, numpy as np
from scipy.integrate import solve_ivp
B,a,k,z,m,r=sp.symbols('B a k z m r',positive=True)
f=B*k**2-(2*B+a)*k+B*(1+a)
ks=B*(1+a)/(B+a)
print("f(k_start) =",sp.factor(sp.simplify(f.subs(k,ks))), " (negative for 0<B<1 => k- < k_start < k+)")
print("1-k_start =",sp.factor(1-ks))
# pool lower bound: min_r L(r,m_p,z) = a(z-B m_p)^2/(1+a) ; FI-min(z) = a(1-B)^2 z^2/(1+a)
L=(B*m-r)**2+a*(z-r)**2
rstar=sp.solve(sp.diff(L,r),r)[0]; print("min_r L(r,m,z) =",sp.factor(sp.simplify(L.subs(r,rstar))))
# r_l < B*delta (inaction band start lies above zero-inflation line => backfire branch)
d=sp.symbols('d',positive=True)
rl=d*((B+a)-sp.sqrt(a*(a+2*B-B**2)))/(1+a)
print("B*d - r_l > 0 equivalent to:",sp.simplify(sp.expand((B*(1+a)-(B+a))**2) - a*(a+2*B-B**2)), "<0 check: =  -a(1-B)^2... ")
# numeric trajectories in (r,Z): from the top with k_top<k-, integrate backward to r->0
Bv,av=0.5,1.0
km=((2*Bv+av)-np.sqrt(av*av+4*av*Bv*(1-Bv)))/(2*Bv)
rhs=lambda t,y:[ (-(y[0]-1)**2+(av/Bv)*(y[0]-Bv))/(y[0]-1) ]   # dk/dt, t=log r
for k0 in [km-0.05, km-0.2, km+0.03, 0.66]:
    sol=solve_ivp(rhs,[0,-12],[k0],max_step=0.01,rtol=1e-10)
    t=sol.t[-1]; kk=sol.y[0,-1]; Z0=kk*np.exp(t)/Bv
    print(f"k_top={k0:.3f}: backward to log r={t:.1f}, k={kk:.4g}, Z={Z0:.4g} (Z at r->0+)")
