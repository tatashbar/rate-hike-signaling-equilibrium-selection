"""Discretized model M'_N for the calibration's shock law: e ~ U[-1,1], nu = sum of two U[-1,1] (s = 1/3), types m = e + nu in [-3,3].
Every operation is algebraic, so the map can be evaluated in outward-rounded interval arithmetic (ia.py).

Unknowns: Pi, X at the nodes p_j = j*dp, j = 1..J, of [-Pbar, Pbar] (Pbar = rho/(1-rho)); both odd in p, piecewise linear.
Stage at prior p (Theorem N): with v = Q/Delta (Q = m + G - r, Delta = m + G - H), local IC becomes
    dv/dm = Phi(v, Dl)/Delta,   Phi(v, D) = (1 - v) + D ((1+a) v^2 - 2 v + 1)/((1+a) v - 1),
in which G' cancels; r between rFI and rgap (no backfire) iff 0 < v < 1/(1+a).
Through-zero: start at the zero m0 of Delta with v0 the smaller root of Phi(., Dl(m0)) = 0 (the c_+ slope), K implicit-Euler
steps to each end type. Anchored at hi (Delta < 0 on [-3,3]): start at m = 3 with v = 1/(1+a), 2K steps down.
Implicit Euler: v_k - v_{k-1} - A_k Phi(v_k, Dl(m_k)) = 0 with A_k = |h|/|Delta(m_k)|. Its root is unique in (0, 1/(1+a)).
Pi_u = kappa * sum_k |h| (v_k - 1) Delta_k f(m_k),  X_u = sum_k |h| v_k Delta_k f(m_k)  (trapezoid; end and start terms are 0).
E[Pi(rho(p+e)) | m] is integrated exactly against the triangular density of nu (antiderivatives K0, K1).
Constrained block as in the main paper: X_c = Xbar + sigma Pibar + p, Pi_c = beta Pibar + kappa X_c."""
import numpy as np, sys
from fractions import Fraction as Fr
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ia import IA, Dual, ex, stack, _up, _dn

def C(x):                      # exact rational -> rigorous interval
    x=Fr(x); return IA.c(float(x.numerator))/IA.c(float(x.denominator))
def hullD(a,b): return Dual(a.v.hull(b.v),a.g.hull(b.g))
def pw(x,pieces):
    """continuous piecewise function of a Dual x: pieces = [(lo, hi, fn)], fn(Dual)->Dual. Hull over the pieces whose domain meets x."""
    out=None
    for lo,hi,fn in pieces:
        msk=(x.v.hi>=lo)&(x.v.lo<=hi)
        if not msk.any(): continue
        y=fn(x)
        big=1e300
        vlo=np.where(msk,y.v.lo,big); vhi=np.where(msk,y.v.hi,-big)
        glo=np.where(msk[...,None],y.g.lo,big); ghi=np.where(msk[...,None],y.g.hi,-big)
        if out is None: out=[vlo,vhi,glo,ghi]
        else: out=[np.minimum(out[0],vlo),np.maximum(out[1],vhi),np.minimum(out[2],glo),np.maximum(out[3],ghi)]
    return Dual(IA(out[0],out[1]),IA(out[2],out[3]))
Q8=C(Fr(1,8)); Q4=C(Fr(1,4)); Q2=C(Fr(1,2)); Q12=C(Fr(1,12)); Q3=C(Fr(1,3))
def zero_like(x): return x*0.0
K0P=[(-np.inf,-2.0,lambda x: zero_like(x)),
     (-2.0,0.0,lambda x: (x+2.0)*(x+2.0)*Q8),
     (0.0,2.0,lambda x: Q2+x*Q2-x*x*Q8),
     (2.0,np.inf,lambda x: zero_like(x)+1.0)]
K1P=[(-np.inf,-2.0,lambda x: zero_like(x)),
     (-2.0,0.0,lambda x: x*x*Q4+x*x*x*Q12-Q3),
     (0.0,2.0,lambda x: x*x*Q4-x*x*x*Q12-Q3),
     (2.0,np.inf,lambda x: zero_like(x))]
def polypieces(n2):
    """Exact pieces of the density f of nu = sum of n2 U[-1,1] and of K0(x) = int_{-n2}^x f, K1(x) = int_{-n2}^x t f(t) dt,
    as lists for pw(): polynomials in (x - left knot), evaluated by Horner in interval arithmetic."""
    import sympy as sp
    t,u=sp.symbols('t u'); n=n2
    # Irwin-Hall density of the sum of n U[0,1] on [k,k+1]: (1/(n-1)!) sum_{i<=k} (-1)^i C(n,i) (u-i)^(n-1); nu = 2 IH - n
    knots=list(range(-n,n+1,2)); fp=[]; K0=[]; K1=[]; c0=sp.Integer(0); c1=sp.Integer(0)
    for kk in range(n):
        ih=sum((-1)**i*sp.binomial(n,i)*(u-i)**(n-1) for i in range(kk+1))/sp.factorial(n-1)
        f=sp.expand(ih.subs(u,(t+n)/sp.Integer(2))/2)
        lo=knots[kk]
        F0=sp.integrate(f,(t,lo,t))+c0; F1=sp.integrate(t*f,(t,lo,t))+c1
        c0=F0.subs(t,knots[kk+1]); c1=F1.subs(t,knots[kk+1])
        for lst,expr in ((fp,f),(K0,F0),(K1,F1)):
            y=sp.symbols('y'); pol=sp.Poly(sp.expand(expr.subs(t,y+lo)),y)
            co=[Fr(int(sp.fraction(c)[0]),int(sp.fraction(c)[1])) for c in reversed(pol.all_coeffs())]   # ascending
            lst.append((float(lo),float(knots[kk+1]),co,lo))
    assert c0==1 and c1==0
    def mk(co,lo):
        cs=[C(c) for c in co]
        def fn(x):
            y=x-float(lo); r=y*0.0+cs[-1]
            for c in reversed(cs[:-1]): r=r*y+c
            return r
        return fn
    def wrap(lst,left,right):
        return [(-np.inf,float(-n),lambda x: zero_like(x)+left)]+[(a,b,mk(co,lo)) for a,b,co,lo in lst]+[(float(n),np.inf,lambda x: zero_like(x)+right)]
    return wrap(fp,0.0,0.0),wrap(K0,0.0,1.0),wrap(K1,0.0,0.0)
CL01=[(-np.inf,0.0,lambda x: zero_like(x)),(0.0,1.0,lambda x: x),(1.0,np.inf,lambda x: zero_like(x)+1.0)]
FNP=[(-np.inf,-2.0,lambda x: zero_like(x)),
     (-2.0,0.0,lambda x: (x+2.0)*Q4),
     (0.0,2.0,lambda x: (2.0-x)*Q4),
     (2.0,np.inf,lambda x: zero_like(x))]

class Model:
    def __init__(s,rho=Fr(4,5),kap=Fr(1,10),sig=Fr(1),a=Fr(10,9),q=Fr(53,200),beta=Fr(99,100),J=16,K=60,n2=2):
        s.rho_f,s.J,s.K=Fr(rho),J,K
        s.R=C(rho); s.k=C(kap); s.sg=C(sig); s.a=C(a); s.q=C(q); s.b=C(beta); s.sh=C(Fr(1,n2+1)); s.n2=n2; s.W=n2+1; s.FNP,s.K0P,s.K1P=polypieces(n2)
        from math import factorial; s.cf=C(Fr(1,2**n2*factorial(n2-1)*2*n2))   # f(m) = L^n2 * cf near an end type
        s.bk=s.b/s.k; Pb=Fr(rho)/(1-Fr(rho)); s.Pb_f=Pb; dp=Pb/J; s.dp_f=dp; s.dp=C(dp)
        s.N=2*J+1; s.nodes_f=[-Pb+dp*i for i in range(s.N)]        # exact node positions
        s.pc=stack([C(y) for y in s.nodes_f])
        s.vmax=C(1)/(s.a+1.0)
        # full Pi = E pi (odd extension): E (N x J)
        E=np.zeros((s.N,J))
        for j in range(1,J+1): E[J+j,j-1]=1.0; E[J-j,j-1]=-1.0
        s.E=E
        s._wbar()
    def interpPi(s,Pd,y):
        y=Fr(y); c=min(int((y-s.nodes_f[0])/s.dp_f),s.N-2); fr=C((y-s.nodes_f[c])/s.dp_f)
        return Pd[c]+(Pd[c+1]-Pd[c])*fr
    # ---------- conditional expectations ----------
    def cells(s,p_f):
        """for prior p (exact), the e-cells of [-1,1] on which Pi(rho(p+e)) is affine: list of (c, ea, eb) with node index c, exact ends."""
        out=[]; lo=s.rho_f*(p_f-1); hi=s.rho_f*(p_f+1)
        for c in range(s.N-1):
            y0,y1=s.nodes_f[c],s.nodes_f[c+1]
            u,w=max(y0,lo),min(y1,hi)
            if w<=u: continue
            out.append((c,u/s.rho_f-p_f,w/s.rho_f-p_f))
        return out
    def condE(s,Pd,p_f,m,need_deriv=True):
        """Pd: Dual (N,) node values (gradient length J). m: Dual (M,). Returns N(m)=int Pi f_nu(m-e) de over [-1,1], its m-derivative,
        S0(m)=int f_nu(m-e) de, S0'(m)."""
        cl=s.cells(p_f); M=m.v.lo.shape[0]; nc=len(cl)
        cidx=np.array([c for c,_,_ in cl]); ea=stack([C(x) for _,x,_ in cl]); eb=stack([C(x) for _,_,x in cl])
        # Pi on cell c in terms of e: Pi_c + (Pi_{c+1}-Pi_c) * rho (e - e_c)/dp = A + B e
        P0=Dual(IA(Pd.v.lo[cidx],Pd.v.hi[cidx]),IA(Pd.g.lo[cidx],Pd.g.hi[cidx]))
        P1=Dual(IA(Pd.v.lo[cidx+1],Pd.v.hi[cidx+1]),IA(Pd.g.lo[cidx+1],Pd.g.hi[cidx+1]))
        ec=stack([C(s.nodes_f[c]/s.rho_f-p_f) for c in cidx])
        Bv=(P1-P0)*(s.R/s.dp); Av=P0-Bv*ec                        # Dual (nc,)
        # broadcast to (M, nc)
        def bcD(d,axis):
            if axis==0: return Dual(IA(d.v.lo[:,None]*np.ones((1,nc)),d.v.hi[:,None]*np.ones((1,nc))),IA(d.g.lo[:,None,:]*np.ones((1,nc,1)),d.g.hi[:,None,:]*np.ones((1,nc,1))))
            return Dual(IA(np.ones((M,1))*d.v.lo[None,:],np.ones((M,1))*d.v.hi[None,:]),IA(np.ones((M,1,1))*d.g.lo[None,:,:],np.ones((M,1,1))*d.g.hi[None,:,:]))
        mm=bcD(m,0); A=bcD(Av,1); B=bcD(Bv,1)
        EA=IA(np.ones((M,1))*ea.lo[None,:],np.ones((M,1))*ea.hi[None,:]); EB=IA(np.ones((M,1))*eb.lo[None,:],np.ones((M,1))*eb.hi[None,:])
        xa=mm-EA; xb=mm-EB
        K0a,K0b=pw(xa,s.K0P),pw(xb,s.K0P); K1a,K1b=pw(xa,s.K1P),pw(xb,s.K1P)
        g_m=A+B*mm
        Nterm=g_m*(K0a-K0b)-B*(K1a-K1b)
        Nv=Nterm.sum(1)
        one=Dual.const(IA.c(np.zeros(M)),m.g.lo.shape[-1])
        S0=pw(m+1.0,s.K0P)-pw(m-1.0,s.K0P)
        if not need_deriv: return Nv,None,S0,None
        fa,fb=pw(xa,s.FNP),pw(xb,s.FNP)
        Nd=(B*(K0a-K0b)+g_m*(fa-fb)-B*(xa*fa-xb*fb)).sum(1)
        S0d=pw(m+1.0,s.FNP)-pw(m-1.0,s.FNP)
        return Nv,Nd,S0,S0d
    def edgeE(s,Pd,p_f,m,side):
        """For |m| >= 1 the conditional density of e given m is linear on its support: side +1 (m in [1,3]) e in [m-2,1] with density
        2 tau on tau = (e-m+2)/(3-m) in [0,1]; side -1 (m in [-3,-1]) e in [-1,m+2], tau = (m+2-e)/(m+3). Then
        E[Pi|m] = int_0^1 Pi(rho(p+e(tau))) 2 tau dtau and dE/dm = int_0^1 Pi_e 2 tau (1-tau) dtau, each cell in closed form.
        This avoids the cancellation in N/S0 near the end types. Returns E, dE/dm, f(m) = (3-|m|)^2/16."""
        cl=s.cells(p_f); M=m.v.lo.shape[0]; nc=len(cl)
        cidx=np.array([c for c,_,_ in cl]); ea=stack([C(x) for _,x,_ in cl]); eb=stack([C(x) for _,_,x in cl])
        P0=Dual(IA(Pd.v.lo[cidx],Pd.v.hi[cidx]),IA(Pd.g.lo[cidx],Pd.g.hi[cidx]))
        P1=Dual(IA(Pd.v.lo[cidx+1],Pd.v.hi[cidx+1]),IA(Pd.g.lo[cidx+1],Pd.g.hi[cidx+1]))
        ec=stack([C(s.nodes_f[c]/s.rho_f-p_f) for c in cidx])
        Bv=(P1-P0)*(s.R/s.dp); Av=P0-Bv*ec
        mm=s._bc(m,0,M,nc); A=s._bc(Av,1,M,nc); B=s._bc(Bv,1,M,nc)
        EA=IA(np.ones((M,1))*ea.lo[None,:],np.ones((M,1))*ea.hi[None,:]); EB=IA(np.ones((M,1))*eb.lo[None,:],np.ones((M,1))*eb.hi[None,:])
        if side>0:
            cp=mm-float(s.n2); L=float(s.W)-mm; t1=pw((cp*(-1.0)+EA)/L,CL01); t2=pw((cp*(-1.0)+EB)/L,CL01); beta=B*L
        else:
            cp=mm+float(s.n2); L=mm+float(s.W); t1=pw((cp+EB*(-1.0))/L,CL01); t2=pw((cp+EA*(-1.0))/L,CL01); beta=B*L*(-1.0)
        alpha=A+B*cp
        nn=s.n2
        def pw_(x,k):
            r=x
            for _ in range(k-1): r=r*x
            return r
        d2=pw_(t2,nn)-pw_(t1,nn); d3=pw_(t2,nn+1)-pw_(t1,nn+1); cn=C(Fr(nn,nn+1))
        E=(alpha*d2+beta*d3*cn).sum(1)
        dE=(B*(d2-d3*cn)).sum(1)
        L1=(float(s.W)-m) if side>0 else (m+float(s.W))
        return E,dE,pw_(L1,nn)*s.cf
    def _bc(s,d,axis,M,nc):
        if axis==0: return Dual(IA(d.v.lo[:,None]*np.ones((1,nc)),d.v.hi[:,None]*np.ones((1,nc))),IA(d.g.lo[:,None,:]*np.ones((1,nc,1)),d.g.hi[:,None,:]*np.ones((1,nc,1))))
        return Dual(IA(np.ones((M,1))*d.v.lo[None,:],np.ones((M,1))*d.v.hi[None,:]),IA(np.ones((M,1,1))*d.g.lo[None,:,:],np.ones((M,1,1))*d.g.hi[None,:,:]))
    def DeltaDl(s,Pd,p_f,m):
        """Delta, Dl, Delta*f at types m (Dual over Pi). Values are the intersection of the plain interval evaluation with the
        centered form in m: V(Pi, M) in V(Pi, mhat) + V_m(Pi, M)(M - mhat), V_m from a Dual in m (mean value theorem; Clarke at kinks).
        This removes the dependency blow-up of N/S0 on narrow m-intervals where S0 is small."""
        out=s._DeltaDl(Pd,p_f,m)
        if not np.any(m.v.hi>m.v.lo): return out
        M=m.v.lo.shape[0]; N=Pd.v.lo.shape[0]
        mh=IA.c(m.v.mid); pt=s._DeltaDl(Pd,p_f,Dual(mh,m.g))
        P0=Dual(Pd.v,IA(np.zeros((N,1)),np.zeros((N,1))))
        aux=s._DeltaDl(P0,p_f,Dual(m.v,IA(np.ones((M,1)),np.ones((M,1)))))
        dm=m.v-mh; res=[]
        for o,p_,x in zip(out,pt,aux):
            cv=p_.v+IA(x.g.lo[...,0],x.g.hi[...,0])*dm
            lo=np.maximum(o.v.lo,cv.lo); hi=np.minimum(o.v.hi,cv.hi)
            if np.any(lo>hi): raise ValueError('empty intersection in DeltaDl')
            res.append(Dual(IA(lo,hi),o.g))
        return tuple(res)
    def _DeltaDl(s,Pd,p_f,m):
        M=m.v.lo.shape[0]; n=m.g.lo.shape[-1]
        e1=float(s.n2-1); up=np.where(m.v.lo>=e1)[0]; dn=np.where(m.v.hi<=-e1)[0]; md=np.where((m.v.lo<e1)&(m.v.hi>-e1))[0]
        Ev=[None]*M
        parts=[]
        if len(md):
            mi=m[md]; Nv,Nd,S0,S0d=s.condE(Pd,p_f,mi)
            parts.append((md,Nv/S0,(Nd*S0-Nv*S0d)/(S0*S0),S0*0.5))
        for idx,sd in ((up,1),(dn,-1)):
            if len(idx): parts.append((idx,)+s.edgeE(Pd,p_f,m[idx],sd))
        def assemble(k):
            vl=np.empty(M);vh=np.empty(M);gl=np.empty((M,n));gh=np.empty((M,n))
            for pr in parts:
                d=pr[k]; vl[pr[0]]=d.v.lo; vh[pr[0]]=d.v.hi; gl[pr[0]]=d.g.lo; gh[pr[0]]=d.g.hi
            return Dual(IA(vl,vh),IA(gl,gh))
        Epi,dEpi,fm=assemble(1),assemble(2),assemble(3)
        Delta=m*(1.0-s.sh)-Epi*s.bk
        Dl=dEpi*s.bk+s.sh
        Df=Delta*fm
        return Delta,Dl,Df
    # ---------- implicit Euler in v ----------
    def Phi(s,v,D):
        w=v*(s.a+1.0)-1.0; Nq=v*v*(s.a+1.0)-v*2.0+1.0
        return (1.0-v)+D*Nq/w
    def Phis(s,v,D):          # Phi, dPhi/dv, dPhi/dD on intervals
        w=v*(s.a+1.0)-1.0; Nq=v*v*(s.a+1.0)-v*2.0+1.0
        return (1.0-v)+D*Nq/w, D*(w*w-s.a)/(w*w)-1.0, Nq/w
    def v_path(s,v0,A,D):
        """v0 Dual scalar, A,D Dual (M,). Returns list of Dual scalars v_1..v_M."""
        out=[]; vp=v0; vmax=float(s.vmax.lo)
        for k in range(A.v.lo.shape[0]):
            Ak=A[k]; Dk=D[k]
            if not (Ak.v.lo>=0 and Dk.v.lo>=0 and Dk.v.hi<=1): raise ValueError('implicit Euler hypotheses fail at step %d'%k)
            am,dm_,vm=float(Ak.v.mid),float(Dk.v.mid),float(vp.v.mid)
            g=lambda x: x-vm-am*((1-x)+dm_*((1+float(s.a.mid))*x*x-2*x+1)/((1+float(s.a.mid))*x-1))
            lo_,hi_=0.0,vmax*(1-1e-15)
            for _ in range(200):
                c=(lo_+hi_)/2
                if g(c)<0: lo_=c
                else: hi_=c
            x=(lo_+hi_)/2
            Gx=IA.c(x)-vp.v-Ak.v*s.Phi(IA.c(x),Dk.v)
            # g'(v) = 1 - A Phi_v >= 1 + A (1 - D + D a) on the band, since Phi_v = -1 + D - D a / w^2 and w^2 <= 1 there
            gam=float(_dn((1.0+Ak.v*(1.0+Dk.v*(s.a-1.0))).lo))
            if not gam>=1.0: gam=1.0
            d0=float(_up(_up(max(abs(Gx.lo),abs(Gx.hi)))/gam))
            L=IA(_dn(x-d0),_up(x+d0))
            if not (L.lo>0 and L.hi<float(s.vmax.lo)): raise ValueError('v enclosure leaves the band at step %d'%k)
            Ph,Pv,PD=s.Phis(L,Dk.v)
            if not (Pv.hi<=0): raise ValueError('dPhi/dv not <= 0')
            den=(1.0-Ak.v*Pv)
            gr=(vp.g+Ak.g*ex(Ph)+Dk.g*ex(Ak.v*PD))*ex(den.inv())
            vp=Dual(L,gr); out.append(vp)
        return out
    # ---------- stage ----------
    def stage(s,Pd,j,mid=None):
        p_f=s.dp_f*j; n=s.J
        # Delta at the end types: E[Pi|m=+-3] = Pi(rho(p+-1))
        d3=s.interpPi(Pd,s.rho_f*(p_f+1))*(-s.bk)+float(s.n2)      # Delta(3) = 2 - (beta/kappa) Pi(rho(p+1)), since e = 1 at m = 3
        dm3=s.interpPi(Pd,s.rho_f*(p_f-1))*(-s.bk)-float(s.n2)
        if dm3.v.hi<0 and d3.v.lo>0: kind='tz'
        elif d3.v.hi<0: kind='hi'
        else: raise ValueError('kind ambiguous or lo at j=%d'%j)
        segs=[]
        if kind=='tz':
            Pm=mid if mid is not None else Pd
            f=lambda x: float(s.DeltaDl(Pm,p_f,Dual.const(IA.c(np.array([x])),n))[0].v.mid[0])
            a_,b_=-s.W+1e-9,s.W-1e-9
            for _ in range(80):
                c=(a_+b_)/2
                if f(c)<0: a_=c
                else: b_=c
            m0=(a_+b_)/2; dl=1e-14
            for _ in range(300):
                lo_=s.DeltaDl(Pd,p_f,Dual.const(IA.c(np.array([m0-dl])),n))[0].v.hi[0]
                hi_=s.DeltaDl(Pd,p_f,Dual.const(IA.c(np.array([m0+dl])),n))[0].v.lo[0]
                if lo_<0<hi_: break
                dl*=1.5
            else: raise ValueError('m0 bracket failed j=%d'%j)
            M0=IA(np.array([m0-dl]),np.array([m0+dl]))
            Dz,Dlz,_=s.DeltaDl(Pd,p_f,Dual.const(M0,n))
            m0d=Dual(M0,-(Dz.g)*ex((1.0-Dlz.v).inv()))
            _,Dl0,_=s.DeltaDl(Pd,p_f,m0d)
            D=Dl0[0]; am=s.a
            bq=(2.0+am)-D*2.0; disc=bq*bq-(am+1.0)*(1.0-D)*(1.0-D)*4.0
            v0=(1.0-D)*2.0/(bq+disc.sqrt())
            for side in (+1,-1):
                h=(Dual.const(IA.c(np.array([float(s.W)*side])),n)-m0d)*(1.0/s.K)
                segs.append((m0d,h,s.K,v0))
        else:
            start=Dual.const(IA.c(np.array([float(s.W)])),n)
            h=Dual.const(IA.c(np.array([-2.0*s.W/(2*s.K)])),n)
            v0=Dual.const(s.vmax,n)[None] if False else Dual(IA(np.array([float(s.vmax.lo)]),np.array([float(s.vmax.hi)])),IA(np.zeros((1,n)),np.zeros((1,n))))
            segs.append((start,h,2*s.K,v0)); m0=None
        Pu=None; Xu=None; vmin=np.inf; vmaxv=-np.inf; Dlr=[np.inf,-np.inf]
        for st,h,KK,v0 in segs:
            ks=IA.c(np.arange(1,KK,dtype=float))
            mk=Dual(st.v[0]+h.v[0]*ks, st.g[0][None,:]*IA(np.ones((KK-1,1)),np.ones((KK-1,1)))+ex(ks)*h.g[0][None,:]) if False else None
            mk=Dual(st.v+h.v*ks, IA(np.ones((KK-1,1))*st.g.lo,np.ones((KK-1,1))*st.g.hi)+ex(ks)*IA(np.ones((KK-1,1))*h.g.lo,np.ones((KK-1,1))*h.g.hi))
            Delta,Dl,Df=s.DeltaDl(Pd,p_f,mk)
            if not (np.all(Delta.v.lo>0) or np.all(Delta.v.hi<0)): raise ValueError('Delta changes sign on a path, j=%d'%j)
            sg=1.0 if Delta.v.lo[0]>0 else -1.0
            habs=h*(1.0 if h.v.lo[0]>0 else -1.0)
            A=Dual(IA(np.ones(KK-1)*habs.v.lo,np.ones(KK-1)*habs.v.hi),IA(np.ones((KK-1,1))*habs.g.lo,np.ones((KK-1,1))*habs.g.hi))/(Delta*sg)
            vs=s.v_path(v0[0] if v0.v.lo.ndim>0 and v0.v.lo.shape!=() else v0,A,Dl)
            V=Dual(stack([x.v for x in vs]),stack([x.g for x in vs]))
            Hw=Dual(IA(np.ones(KK-1)*habs.v.lo,np.ones(KK-1)*habs.v.hi),IA(np.ones((KK-1,1))*habs.g.lo,np.ones((KK-1,1))*habs.g.hi))
            sP=((V-1.0)*Df*Hw).sum(0)*s.k; sX=(V*Df*Hw).sum(0)
            Pu=sP if Pu is None else Pu+sP; Xu=sX if Xu is None else Xu+sX
            vmin=min(vmin,float(V.v.lo.min())); vmaxv=max(vmaxv,float(V.v.hi.max())); Dlr=[min(Dlr[0],float(Dl.v.lo.min())),max(Dlr[1],float(Dl.v.hi.max()))]
        return Pu,Xu,kind,m0,dict(vmin=vmin,vmax=vmaxv,Dl_lo=Dlr[0],Dl_hi=Dlr[1])
    # ---------- constrained block ----------
    def _wbar(s):
        """Wbar (J x N): Pibar(p_j) = (1/(2 rho)) int_{rho(p_j-1)}^{rho(p_j+1)} Pi(y) dy, exact in Pi's node values."""
        J,N=s.J,s.N; Wl=np.zeros((J,N)); Wh=np.zeros((J,N))
        for j in range(1,J+1):
            p=s.dp_f*j; ya,yb=s.rho_f*(p-1),s.rho_f*(p+1); acc=[Fr(0)]*N
            for c in range(N-1):
                y0,y1=s.nodes_f[c],s.nodes_f[c+1]; u,v=max(y0,ya),min(y1,yb)
                if v<=u: continue
                acc[c]+=((y1-u)**2-(y1-v)**2)/(2*s.dp_f); acc[c+1]+=((v-y0)**2-(u-y0)**2)/(2*s.dp_f)
            for c in range(N):
                w=C(acc[c]/(2*s.rho_f)); Wl[j-1,c]=w.lo; Wh[j-1,c]=w.hi
        W=IA(Wl,Wh)
        # times E (exact +-1, 0): W E
        s.WE=IA(Wl@np.maximum(s.E,0)-Wh@np.maximum(-s.E,0),Wh@np.maximum(s.E,0)-Wl@np.maximum(-s.E,0))
        s.WE=IA(_dn(s.WE.lo-1e-13*np.abs(s.WE.lo)-1e-300),_up(s.WE.hi+1e-13*np.abs(s.WE.hi)+1e-300))
    def F(s,x,xmid=None):
        """x: IA (2J,). Returns F = T(x) - x (IA (2J,)), Jacobian enclosure (IA (2J,2J)), info per prior."""
        J=s.J; pi=x[:J]; X=x[J:]
        Pfull=IA(s.E.clip(0)@pi.lo-(-s.E).clip(0)@pi.hi, s.E.clip(0)@pi.hi-(-s.E).clip(0)@pi.lo)
        Pd=Dual(Pfull,IA(s.E,s.E))
        Pm=None
        if xmid is not None:
            pm=xmid[:J]; Pm=Dual(IA.c(s.E@pm),IA(s.E,s.E))
        Pu=[];Xu=[];info=[]
        for j in range(1,J+1):
            a_,b_,kd,m0,inf=s.stage(Pd,j,Pm); Pu.append(a_[0] if a_.v.lo.shape else a_); Xu.append(b_[0] if b_.v.lo.shape else b_); inf.update(kind=kd,m0=m0); info.append(inf)
        PuV=stack([u.v for u in Pu]); PuG=stack([u.g for u in Pu]); XuV=stack([u.v for u in Xu]); XuG=stack([u.g for u in Xu])
        def mv(M,v): return (M*IA(v.lo[None,:],v.hi[None,:])).sum(1)
        Pbar=mv(s.WE,pi); Xbar=mv(s.WE,X); p=s.pc[s.J+1:]
        Xc=Xbar+s.sg*Pbar+p; Pic=s.b*Pbar+s.k*Xc
        q=s.q
        FP=q*Pic+(1.0-q)*PuV-pi; FX=q*Xc+(1.0-q)*XuV-X
        Id=IA(np.eye(J),np.eye(J))
        JPP=q*(s.b+s.k*s.sg)*s.WE+(1.0-q)*PuG-Id; JPX=q*s.k*s.WE
        JXP=q*s.sg*s.WE+(1.0-q)*XuG; JXX=q*s.WE-Id
        Fv=IA(np.concatenate([FP.lo,FX.lo]),np.concatenate([FP.hi,FX.hi]))
        Jm=IA(np.block([[JPP.lo,JPX.lo],[JXP.lo,JXX.lo]]),np.block([[JPP.hi,JPX.hi],[JXP.hi,JXX.hi]]))
        return Fv,Jm,info

import os
def envpar():
    """rho, kappa, sigma from MN_RHO, MN_KAP, MN_SIG (exact fractions, e.g. 7/10); defaults are the benchmark's."""
    d={}
    for k,e in (('rho','MN_RHO'),('kap','MN_KAP'),('sig','MN_SIG')):
        if os.environ.get(e): d[k]=Fr(os.environ[e])
    if os.environ.get('MN_N2'): d['n2']=int(os.environ['MN_N2'])
    return d
def envtag():
    d=envpar(); return ''.join('_%s%s'%(k,str(v).replace('/','o')) for k,v in sorted(d.items()))
