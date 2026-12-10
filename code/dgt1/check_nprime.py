# Checks for the closed proof of Theorem N' (node play, D_l>1). Non-linear H,G with D_l varying; m0 interior.
import sympy as sp, numpy as np
from scipy.integrate import solve_ivp
# 1. identities
P,Q,a,Hp,Gp,lam,Dl,D=sp.symbols('P Q a Hp Gp lam Dl D',real=True)
rp=(Hp*P+a*Gp*Q)/(P+a*Q)
print('P\'=aDQ/(P+aQ):',sp.simplify((Hp-rp)-a*Q*(Hp-Gp)/(P+a*Q))==0)
Dt=sp.symbols('Delta',positive=True)
print('rFI-r=(P+aQ)/(1+a) and =Delta(a-(1+a)lam) at P=-lam*Delta,Q=(1-lam)Delta:',sp.simplify((P+a*Q).subs({P:-lam*Dt,Q:(1-lam)*Dt})-Dt*(a-(1+a)*lam))==0)
# 2. numerical: H(m)=0.5m+0.3m^2... choose H,G so Delta=m+G-H has one decreasing zero with D_l>1 near it
a_=1.0
G=lambda m:0.3*m; Gd=lambda m:0.3
H=lambda m:0.3*m+1.02*m+0.02*np.sin(3*m); Hd=lambda m:0.3+1.02+0.06*np.cos(3*m)   # D_l=1.02+0.06cos(3m) in [0.96,1.08]
Delta=lambda m:m+G(m)-H(m)
from scipy.optimize import brentq
m0=brentq(Delta,-0.5,0.5); print('m0',m0,'D_l(m0)',Hd(m0)-Gd(m0),'Delta(-1),Delta(1)',Delta(-1),Delta(1))
def f(m,y):
    r=y[0]; Pv=H(m)-r; Qv=m+G(m)-r; return [(Hd(m)*Pv+a_*Gd(m)*Qv)/(Pv+a_*Qv)]
lo=-1.0
for l0 in [0.0,-0.5,-3.0]:
    r0=H(lo)+l0*Delta(lo)    # P=-lam*Delta
    s=solve_ivp(f,[lo,m0-1e-9],[r0],rtol=1e-11,atol=1e-13,dense_output=True)
    ms=np.linspace(lo,m0-1e-9,2000); Pv=H(ms)-s.sol(ms)[0]
    print(f'lam(lo)={l0}: P increasing {np.all(np.diff(Pv)>=-1e-12)}, P(m0-)={Pv[-1]:.5f} (>0 means jump at node)')
# FI branch from lo: lambda -> lambda_s(D_l(m0))
lF=a_/(1+a_); eps=1e-7
r0=H(lo)+(lF+1e-4)*Delta(lo)
s=solve_ivp(f,[lo,m0-1e-12],[r0],rtol=1e-12,atol=1e-14,dense_output=True,method='LSODA')
for mm in [m0-1e-2,m0-1e-4,m0-1e-6,m0-1e-8]:
    Pv=H(mm)-s.sol(mm)[0]; print('m0-m',m0-mm,'lambda',-Pv/Delta(mm))
Dm=Hd(m0)-Gd(m0); disc=a_*(a_-4*Dm*(Dm-1)); ls=(-(a_*(1-2*Dm))-np.sqrt(disc))/(2*(1+a_)*(Dm-1))
print('lambda_s(D_l(m0))',ls)
# continuation of a lam(lo)<=0 branch past m0 to hi: S=P+aQ stays >0, so r(hi)<rFI(hi) and hi gains above the range
for l0 in [0.0,-0.5,-3.0]:
    r0=H(lo)+l0*Delta(lo); s=solve_ivp(f,[lo,1.0],[r0],rtol=1e-11,atol=1e-13,dense_output=True)
    ms=np.linspace(m0+1e-6,1.0,3000); r=s.sol(ms)[0]; Pv=H(ms)-r; Qv=ms+G(ms)-r; S=Pv+a_*Qv; lamv=-Pv/Delta(ms)
    Db=1.08; lb=(-(a_*(1-2*Db))+np.sqrt(a_*(a_-4*Db*(Db-1))))/(2*(1+a_)*(Db-1))
    print(f'lam(lo)={l0}: hi side min S={S.min():.4f} >0, min lambda={lamv.min():.3f} >= lambda_b(Dbar)={lb:.3f}: {lamv.min()>=lb-1e-9}')
