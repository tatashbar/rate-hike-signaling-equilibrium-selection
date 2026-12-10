# First-order sensitivity of the q=0 stage outcome S(phi) = Pi_new at the canonical point, computed model (a=1,s=1/2, e,nu~U[-1,1]).
import numpy as np
from scipy import integrate
a=1.0; s=0.5; beta=0.99
def Phi(l,D): return a*D*(1-l)/((1+a)*l-a)-l*(1-D)
# conventional root lambda0 = (u+-D)/(1-D)
D=s; u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); l0=(u-D)/(1-D)
h=1e-7
PhL=(Phi(l0+h,D)-Phi(l0-h,D))/(2*h); PhD=(Phi(l0,D+h)-Phi(l0,D-h))/(2*h)
print('lambda0',l0,'Phi',Phi(l0,D),'Phi_l',PhL,'Phi_D',PhD)
k=-PhL/(1-s); c=PhD/(1-s); print('k',k,'c',c)
f=lambda m:(2-abs(m))/4
def A(t):
    F=lambda m: 0.25*(2*m**(2-k)/(2-k)-m**(3-k)/(3-k))
    return F(2.0)-F(t)
def omp(t):
    F=lambda m: 0.25*(2*m**(2-k)/(2-k)-m**(3-k)/(3-k))
    return (k-1)*(t**(k-2)*F(2.0)-0.25*(2/(2-k)-t/(3-k)))-f(t)
# kernel in e: functional = beta*[ l0/2*int phi + (1-s)c * int_0^2 (W(t)+W(-t)) omp(t) dt ]
# W(t)=(1/(2-t)) int_{t-1}^1 phi(e)de (t>=0); W(-t)=(1/(2-t)) int_{-1}^{1-t} phi(e) de
# => coefficient of phi(e): int_{t: t-1<=e} omp(t)/(2-t) dt + int_{t: e<=1-t} omp(t)/(2-t) dt
ts=np.linspace(1e-9,2-1e-9,4001); om=np.array([omp(t) for t in ts])
g=om/(2-ts)
from scipy.integrate import cumulative_trapezoid as ct
G=ct(g,ts,initial=0)   # G(T)=int_0^T g
def coef(e):
    # t <= e+1 and t<=1-e
    T1=min(e+1,2); T2=min(1-e,2)
    return np.interp(T1,ts,G)+np.interp(T2,ts,G)
es=np.linspace(-1,1,2001)
kap=np.array([l0/2+(1-s)*c*coef(e) for e in es])
print('int omp',np.trapezoid(om,ts))
L0=beta*np.trapezoid(np.abs(kap),es); print('L0',L0, ' sum-of-parts bound', beta*(l0+ (1-s)*c*np.trapezoid(np.abs([coef(e) for e in es]),es)))
print('kap at e=-1,0,1',kap[0],kap[1000],kap[-1], 'int kap', np.trapezoid(kap,es))
print('rho bound 1/L0', 1/L0)
print('min kap',kap.min(),'at e',es[kap.argmin()])
print('G range',G.min(),G.max(),'G(1)',np.interp(1,ts,G),'G(2)',G[-1])
print('needed: G(e+1)+G(1-e) >', -l0/(2*(1-s)*c))
