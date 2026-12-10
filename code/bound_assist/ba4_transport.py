# bound_assist 4 (float, not rigorous): the point-evaluation ("transport") part of DT at anchored nodes.
# For an anchored path, a spike of Pi at the window top tau(p)=rho(p+e/2) changes lambda by
# (beta/kappa) u(tau) psi(t), psi the singular solution of the linearized lambda equation, psi ~ c t^{-1/2},
# c = 1/(2 sqrt(2 D_e |Delta_e|)).  The coefficient of u(tau(p)) in DT_Pi u is a(p) = -(1-q) beta int psi Delta dens dm.
import sys,numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project'))
from r13_solve import qof
b,k=0.99,0.1; bk=b/k
rho=float(sys.argv[3]) if len(sys.argv)>3 else 0.5; Pb=rho/(1-rho)
def setup(xfile,Np):
    x=np.load(xfile); Pi=x[:Np]; pc=np.linspace(-Pb,Pb,Np); sl=np.diff(Pi)/np.diff(pc); return Pi,pc,sl
def WG(Pi,pc,sl,p,m):
    """W, G, D, Delta at scalar m (exact for PL Pi, the code's formulas)."""
    F=lambda z: 2*z-z*z
    if m>=0:
        sig=np.clip((pc/rho-p-m+1)/(2-m),0,1); Fs=F(sig); W=np.sum((Fs[1:]-Fs[:-1])*sl)
        G=np.interp((m-1+p)*rho,pc,Pi)+W*(2-m)*rho/2
    else:
        sig=np.clip((-(pc/rho)+p+m+1)/(2+m),0,1); Fs=F(sig); W=np.sum((Fs[:-1]-Fs[1:])*sl)
        G=np.interp((m+1+p)*rho,pc,Pi)-W*(2+m)*rho/2
    D=W*bk*rho/2+0.5; Dl=m/2-G*bk
    return W,G,D,Dl
Phi=lambda l,D: D*(1-l)/(2*l-1)-l*(1-D)
PhiL=lambda l,D: -D/(2*l-1)**2-(1-D)
def anchored(Pi,pc,sl,p,e,t0=1e-9):
    """e=+2 (hi) or -2 (lo). returns a(p) and diagnostics."""
    d=-np.sign(e)                       # m = e + d t
    mof=lambda t: e+d*t
    _,_,De,Dle=WG(Pi,pc,sl,p,e-np.sign(e)*1e-12)
    c=1/(2*np.sqrt(2*De*abs(Dle)))
    w0=np.sqrt(2*De*t0/abs(Dle))
    def rhs(t,y):
        w,phi,I=y; m=mof(t); _,_,D,Dl=WG(Pi,pc,sl,p,m); l=(1+w)/2
        dw=2*Phi(l,D)/abs(Dl); dphi=(PhiL(l,D)/abs(Dl)+0.5/t)*phi
        psi=phi/np.sqrt(t); dens=(2-abs(m))/4
        return [dw,dphi,psi*Dl*dens]
    sol=solve_ivp(rhs,[t0,4.0-1e-9],[w0,c,0.0],method='LSODA',rtol=1e-10,atol=1e-13)
    w,phi,I=sol.y[:,-1]
    I+=c*Dle*(2*np.sqrt(t0))*0.0      # the piece on [0,t0] is O(t0^{3/2}): psi~c t^{-1/2}, dens~t/4
    return dict(p=p,e=e,De=De,Dle=Dle,c=c,intpsiDdens=I,a=-(1-QQ)*b*I,lam_end=(1+w)/2,ok=sol.success)
if __name__=='__main__':
    Np=int(sys.argv[1]) if len(sys.argv)>1 else 32; K=int(sys.argv[2]) if len(sys.argv)>2 else 40
    ff=float(sys.argv[4]) if len(sys.argv)>4 else 0.1
    QQ=float(qof(rho,ff))
    fn=sys.argv[5] if len(sys.argv)>5 else __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project','')+'r13_x_%d_%d.npy'%(Np,K)
    Pi,pc,sl=setup(fn,Np); amax=0
    for j,p in enumerate(pc):
        _,_,_,d2=WG(Pi,pc,sl,p,2-1e-12); _,_,_,dm2=WG(Pi,pc,sl,p,-2+1e-12)
        if d2<0: r=anchored(Pi,pc,sl,p,2.0)
        elif dm2>0: r=anchored(Pi,pc,sl,p,-2.0)
        else: continue
        amax=max(amax,abs(r['a']))
        print('j=%2d p=%+.4f e=%+d D_e=%.4f Delta_e=%+.4f a=%+.5f  ok=%s'%(j,p,r['e'],r['De'],r['Dle'],r['a'],r['ok']))
    print('rho=%.1f f=%.2f q=%.4f max|a|=%.2e'%(rho,ff,QQ,amax))
