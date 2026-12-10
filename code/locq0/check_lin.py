# Validate the first-order formula S'(phi)=beta*int kappa*phi by solving the non-linear q=0 stage problem (c+ play) for small phi.
import numpy as np
from scipy.integrate import solve_ivp, quad
exec(open('kernel.py').read().split("print('min kap'")[0].replace("print(","(lambda *a,**k:None)("))
kapf=lambda e: np.interp(e,es,kap)
kappa=0.1
def W(phi,m):
    if m>=0: lo,hi=m-1,1
    else: lo,hi=-1,m+1
    return quad(phi,lo,hi,limit=200)[0]/(hi-lo)
def Wp(phi,m,h=1e-5):
    if m>=0: return (W(phi,m+h)-W(phi,max(m-h,0)))/(m+h-max(m-h,0)) if m>h else (W(phi,m+h)-W(phi,m))/h
    return (W(phi,min(m+h,-1e-12))-W(phi,m-h))/(min(m+h,-1e-12)-(m-h)) if m<-h else (W(phi,m)-W(phi,m-h))/h
def lam_c(D):
    u=((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a)); return (u-D)/(1-D)
def S(phi):
    Dl=lambda m: s+beta/kappa*Wp(phi,m)
    Del=lambda m: (1-s)*m-beta/kappa*W(phi,m)
    from scipy.optimize import brentq
    m0=brentq(Del,-0.5,0.5)
    tot=0
    for side in (1,-1):
        mstart=m0+side*1e-6
        l0s=lam_c(Dl(m0+side*1e-9))
        end=2*side-side*1e-6
        sol=solve_ivp(lambda m,l: [Phi(l[0],Dl(m))/Del(m)],[mstart,end],[l0s],rtol=1e-10,atol=1e-12,dense_output=True,max_step=0.02)
        g=lambda m: sol.sol(m)[0]*Del(m)*(2-abs(m))/4
        tot+=side*quad(g,min(mstart,end),max(mstart,end),limit=400)[0]*side
    return -kappa*tot
for name,phi in [('const',lambda e:1.0),('sin3e',lambda e:np.sin(3*e)),('e^2-1/3',lambda e:e*e-1/3),('exp(e)',lambda e:np.exp(e)),('cos2e',lambda e:np.cos(2*e))]:
    for eps in (1e-3,2e-3):
        ph=lambda e,phi=phi,eps=eps: eps*phi(e)
        Sv=S(ph); lin=beta*eps*quad(lambda e: kapf(e)*phi(e),-1,1,limit=200)[0]
        print(f'{name:8s} eps={eps:.0e}  S={Sv:.6e}  linear={lin:.6e}  ratio={Sv/lin:.5f}')
