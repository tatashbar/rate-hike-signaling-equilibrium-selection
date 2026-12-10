# Bound on the second derivative of the certain part of T(u_N) - u_N on each piece (Lemma 10 / (G3a)).
# Certain part: Pi_c = (beta+kappa*sigma)*Pibar + kappa*(Xbar + p), X_c = Xbar + sigma*Pibar + p, weighted by q.
# On a piece (no node crossing by rho(p+-1)), u_N is linear in p, and Pibar'' = (rho/2)[Pi'(rho(p+1)) - Pi'(rho(p-1))] is constant.
import sys,numpy as np
import os; _PR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','project'); sys.path.insert(0,_PR)
from r13_solve import qof
from fractions import Fraction as Fr
x=np.load(os.path.join(_PR,'r13_x_32_40.npy')); n=32; rho=0.5; beta,kappa,sigma=0.99,0.1,1.0
q=float(qof(0.5,0.1)); h=2/(n-1); rad=1e-9
Pi,X=x[:n],x[n:]; sP=np.diff(Pi)/h; sX=np.diff(X)/h
dP=sP.max()-sP.min()+4*rad/h; dX=sX.max()-sX.min()+4*rad/h   # worst slope difference, box radius included
Pbb=rho/2*dP; Xbb=rho/2*dX
C2P=q*((beta+kappa*sigma)*Pbb+kappa*Xbb); C2X=q*(Xbb+sigma*Pbb)
hs=0.0171
print('q=%.4f  Pi slopes [%.6f,%.6f]  X slopes [%.6f,%.6f]'%(q,sP.min(),sP.max(),sX.min(),sX.max()))
print('certain part: C2_Pi <= %.3e, C2_X <= %.3e; interpolation terms h_s^2 C2/8: Pi %.2e, X %.2e'%(C2P,C2X,hs**2*C2P/8,hs**2*C2X/8))
for C2u in (1e-2,1e-3,1.2e-4):
    iP=hs**2*(C2u+C2P)/8; iX=hs**2*(C2u+C2X)/8
    print('uninformed C2=%.1e: ||delta||_w <= max(%.4e, 0.25*%.4e) = %.4e'%(C2u,1.882e-6+iP,1.882e-5+iX,max(1.882e-6+iP,0.25*(1.882e-5+iX))))
