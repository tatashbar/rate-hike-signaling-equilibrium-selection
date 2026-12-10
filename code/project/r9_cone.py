# Round 9: invariant slope interval [L,S] for Pi' (Proposition I), using the Phillips reduction.
# Inputs: lambda range [lo,hi] and T2 range [-Tm,Tp]; output the fixed interval and the D3 checks.
import numpy as np, sys
sys.path.insert(0,'.')
from r2_qcurve import qstar
from r3_qM import qM
b,k,sg=0.99,0.1,1.0
def cone(rho,q,lo,hi,Tm,Tp):
    c=rho*(1+b+k*sg); d=b*rho**2
    # S = q(cS - dL + k) + (1-q)(b rho hi S + Tp);  L = q(cL - dS + k) + (1-q)(b rho lo L - Tm)
    A=np.array([[1-q*c-(1-q)*b*rho*hi, q*d],[q*d, 1-q*c-(1-q)*b*rho*lo]]); rhs=np.array([q*k+(1-q)*Tp, q*k-(1-q)*Tm])
    S,L=np.linalg.solve(A,rhs); rad=max(abs(np.linalg.eigvals(np.array([[q*c+(1-q)*b*rho*hi,-q*d],[-q*d,q*c+(1-q)*b*rho*lo]]))))
    psis=k/(b*rho)
    return S,L,S/psis,(1+sg*k)*L-b*rho*S,rad
rows=[(0.5,0.1,0.8286,0.8376,9.05e-07,1.57e-09),(0.5,0.4,0.7158,0.8694,2.41e-04,5.34e-08),(0.5,0.7,0.6703,0.9194,1.55e-03,1.83e-06),(0.5,0.95,0.6496,0.9800,4.40e-03,3.63e-06),
      (0.7,0.1,0.7727,0.7813,2.58e-06,4.24e-10),(0.7,0.4,0.6647,0.8118,3.02e-04,6.49e-08),(0.7,0.7,0.6272,0.8562,1.99e-03,1.97e-06),(0.7,0.95,0.6095,0.9190,5.42e-03,2.22e-05),
      (0.9,0.1,0.7147,0.7323,1.46e-06,3.43e-09),(0.9,0.4,0.6216,0.7459,1.56e-04,1.14e-10),(0.9,0.7,0.5947,0.7621,6.51e-04,3.96e-09),(0.9,0.95,0.5827,0.7787,1.21e-03,1.95e-07)]
print("rho f q | S/psi* | L | (1+sk)L-b rho S (>=0 for D-2) | contraction rate | worst lambda-range for S<psi*")
for rho,f,lo,hi,Tm,Tp in rows:
    qs=qstar(0.5,b,k,sg,rho); qm=qM(0.5,b,k,sg,rho,1.0)[0]; q=qm+f*(qs-qm)
    S,L,ratio,d2,rad=cone(rho,q,lo,hi,Tm,Tp)
    # how wide may the lambda range be (symmetric widening around measured) before S hits psi*?
    print(rho,f,round(q,4),'| %.4f | %.4f | %.4f | %.3f'%(ratio,L,d2,rad))
