import sympy as sp
q,D,s,b,k,sg,rho,psi,R,X=sp.symbols('q D s b k sigma rho psi R X')
G=psi*(1-q*rho)-((1-q*rho)*(q*k*(1+sg*rho*psi)+q*b*rho*psi+(1-q)*b*rho*psi*R)+q*k*rho*(q*(1+sg*rho*psi)+(1-q)*X))
P=sp.Poly(sp.expand(G),q); print("degree in q:",P.degree()); 
for i,c in enumerate(reversed(P.all_coeffs())): print(i,sp.factor(c))
u,a=sp.symbols('u a')
Rv=(D-u)/(D-1); Xv=(1-u)*b*rho*psi/(k*(D-1))
c2=sp.simplify(-rho*(R*b*psi*rho - X*k - b*psi*rho)).subs({R:Rv,X:Xv}); print("q^2 coeff after substitution:",sp.simplify(c2))
G1=sp.simplify(G.subs(q,1).subs({R:Rv,X:Xv})); print("G(1,D)-[psi((1-rho)(1-b rho)-sigma k rho)-k] =",sp.simplify(G1-(psi*((1-rho)*(1-b*rho)-sg*k*rho)-k)))
# numeric check of closed form q_M against r3_qM
import numpy as np, sys; sys.path.insert(0,'.')
from r3_qM import qM, u_conv
def qM_closed(s_,b_,k_,sg_,rho_,a_):
    DM=1-rho_*(1-s_); ps=k_*(1-s_)*(1-rho_)/(s_*b_*rho_); uu=u_conv(DM,a_); RM=(DM-uu)/(DM-1)
    G0=ps*(1-b_*rho_*RM); G1=ps*((1-rho_)*(1-b_*rho_)-sg_*k_*rho_)-k_
    return G0/(G0-G1) if G1<0 else np.inf
rng=np.random.default_rng(3); worst=0
for t in range(5000):
    s_=rng.uniform(0.05,0.99); rho_=rng.uniform(0.05,0.99); b_=rng.uniform(0.9,0.999); k_=10**rng.uniform(-2.5,0); sg_=10**rng.uniform(-1,1); a_=10**rng.uniform(-2,3)
    x=qM(s_,b_,k_,sg_,rho_,a_)[0]; y=qM_closed(s_,b_,k_,sg_,rho_,a_)
    if np.isfinite(y) and y<1: worst=max(worst,abs(x-y)/y)
    elif x<1: worst=max(worst,1.0)
print("max rel diff closed vs polynomial q_M:",worst)
