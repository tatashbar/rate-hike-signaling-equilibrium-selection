# Round 13: a fully algebraic discretization of the dynamic map (model M_N), evaluable in interval arithmetic.
# Pi, X piecewise linear on Np nodes of [-Pbar,Pbar]; exact window integrals (Lemma B form);
# stage weight lambda by implicit Euler in the path distance; trapezoid in m on path nodes.
import numpy as np, sys
from fractions import Fraction as Fr
sys.path.insert(0,'.')
from r13_ia import IA, Dual, ex, stack
def I(num,den=1): return IA.c(float(num))/IA.c(float(den)) if not isinstance(num,Fr) else IA.c(float(num.numerator))/IA.c(float(num.denominator))
class Disc:
    def __init__(s,rho=Fr(1,2),q=None,Np=32,K=60,Na=121,ga=1):
        s.ga=ga   # round 15: grading power of the anchored first segment (1 = uniform, as in round 13)
        assert Na%2==1
        s.rho=rho; s.Np,s.K,s.Na=Np,K,Na
        s.b=I(99,100); s.k=I(1,10); s.sg=IA.c(1.0); s.R=I(rho)
        s.Pb=I(rho/(1-rho)); s.q=I(q)
        s.dp=(2*s.Pb)/(Np-1); s.pc=stack([-s.Pb+s.dp*j for j in range(Np)])   # node positions (IA, shape Np)
        s.bk=s.b/s.k; s.psis=s.k/(s.b*s.R)
        s.n=Np
        s._wbar()
    # ---------- helpers ----------
    def onehot(s,idx):
        z=np.zeros(np.shape(idx)+(s.n,)); np.put_along_axis(z,np.asarray(idx)[...,None],1.0,axis=-1); return IA(z,z)
    def PiD(s,Pi):            # Pi: IA (n,) -> Dual with identity gradient
        e=np.eye(s.n); return Dual(Pi,IA(e,e))
    def gather(s,PiDual,idx):
        idx=np.asarray(idx); return Dual(IA(PiDual.v.lo[idx],PiDual.v.hi[idx]),IA(PiDual.g.lo[idx],PiDual.g.hi[idx]))
    def interp(s,Pd,y):
        """piecewise-linear Pi at Dual y (any shape); hull over candidate cells."""
        dpf=float(s.dp.mid); c0=np.clip(np.floor((y.v.lo+float(s.Pb.mid))/dpf-1e-7).astype(int),0,s.n-2)
        c1=np.clip(np.floor((y.v.hi+float(s.Pb.mid))/dpf+1e-7).astype(int),0,s.n-2)
        if np.any(c1-c0>2): raise ValueError('interp straddles >2 cells')
        out=None
        for d in range(int((c1-c0).max())+1):
            c=np.minimum(c0+d,c1)
            Pc=s.gather(Pd,c); Pc1=s.gather(Pd,c+1); pcx=IA(s.pc.lo[c],s.pc.hi[c])
            val=Pc+(y-pcx)*((Pc1-Pc)/s.dp)
            out=val if out is None else Dual(out.v.hull(val.v),out.g.hull(val.g))
        return out
    def slopes(s,Pd):   # Dual (n-1,)
        return (s.gather(Pd,np.arange(1,s.n))-s.gather(Pd,np.arange(0,s.n-1)))/s.dp
    def clip01(s,z):
        lo=np.clip(z.v.lo,0,1); hi=np.clip(z.v.hi,0,1)
        inside=(z.v.lo>=0)&(z.v.hi<=1); out=(z.v.hi<=0)|(z.v.lo>=1)
        g=z.g; gz=IA(np.zeros_like(g.lo),np.zeros_like(g.hi))
        gl=np.where(inside[...,None],g.lo,np.where(out[...,None],0.0,np.minimum(g.lo,0.0)))
        gh=np.where(inside[...,None],g.hi,np.where(out[...,None],0.0,np.maximum(g.hi,0.0)))
        return Dual(IA(lo,hi),IA(gl,gh))
    # ---------- the stage at one p ----------
    def WG(s,Pd,sl,p,m,side=None):
        """W(m), G(m) at Dual nodes m (shape (M,)), one branch: side=+1 uses the m>=0 formulas, -1 the m<=0 ones."""
        if side is None:
            side=1 if np.all(m.v.lo>0) else (-1 if np.all(m.v.hi<0) else 0)
        if side==1 and not np.all(m.v.lo>=0): raise ValueError('node not in [0,2]')
        if side==-1 and not np.all(m.v.hi<=0): raise ValueError('node not in [-2,0]')
        if side==0: raise ValueError('node straddles m=0')
        pos=np.full(m.v.lo.shape,side==1)
        M=m.v.lo.shape[0]; C=s.n-1
        mm=Dual(ex(m.v),IA(m.g.lo[:,None,:],m.g.hi[:,None,:]))          # (M,1)
        pcl=IA(s.pc.lo[None,:],s.pc.hi[None,:])                          # (1,n) node positions
        F=lambda z: z*2-z*z
        if side==1:
            sig=s.clip01((pcl/s.R-p-mm+1.0)/(2.0-mm))                    # (M,n)
            Fs=F(sig); seg=Fs[:,1:]-Fs[:,:-1]
            ybase=(mm-1.0)
        else:
            sig=s.clip01((-(pcl/s.R)+p+mm+1.0)/(2.0+mm))
            Fs=F(sig); seg=Fs[:,:-1]-Fs[:,1:]
        slb=Dual(IA(sl.v.lo[None,:],sl.v.hi[None,:]),IA(sl.g.lo[None,:,:],sl.g.hi[None,:,:]))
        W=(seg*slb).sum(1)
        if side==1:
            G=s.interp(Pd,(m-1.0+p)*s.R)+W*((2.0-m)*(s.R/2.0))
        else:
            G=s.interp(Pd,(m+1.0+p)*s.R)-W*((2.0+m)*(s.R/2.0))
        D=W*(s.bk*s.R/2.0)+0.5
        Dl=m*0.5-G*s.bk
        return W,G,D,Dl
    def edges(s,Pd,p):
        G2=s.interp(Pd,Dual.const(s.R*(p+1.0),s.n)); Gm2=s.interp(Pd,Dual.const(s.R*(p-1.0),s.n))
        return (1.0-G2*s.bk), (-1.0-Gm2*s.bk)
    @staticmethod
    def Phi(l,D): return D*(1.0-l)/(l*2.0-1.0)-l*(1.0-D)
    def lam_path(s,lam0,A,D,box):
        """implicit Euler: lam_{k+1} - lam_k - A_{k+1} Phi(lam_{k+1},D_{k+1}) = 0. A,D Duals over steps. returns Duals list"""
        lams=[lam0]; l=lam0
        for k in range(A.v.lo.shape[0]):
            Ak=A[k]; Dk=D[k]
            # float solve
            lm=float(l.v.mid); a=float(Ak.v.mid); dd=float(Dk.v.mid)
            g=lambda x: x-lm-a*(dd*(1-x)/(2*x-1)-x*(1-dd))
            lo_,hi_=0.5+1e-15,1.0-1e-15
            for _ in range(200):
                mid=(lo_+hi_)/2
                if g(mid)<0: lo_=mid
                else: hi_=mid
            x=(lo_+hi_)/2
            # enclosure of the root over the box by the mean-value form: g_lambda = 1 - A*Phi_lambda >= 1
            if box:
                Gx=IA.c(x)-l.v-Ak.v*self_Phi(IA.c(x),Dk.v)
                d0=float(np.nextafter(max(abs(Gx.lo),abs(Gx.hi)),np.inf))
                if x-d0<=0.5: raise ValueError('lambda enclosure reaches 1/2')
                L0=IA(x-d0,x+d0); w0=L0*2.0-1.0
                # round 14 fix: g_lambda >= 1 needs A >= 0, D <= 1 and w in (0,1]; check them on the box
                if not (np.all(Ak.v.lo>=0) and np.all(Dk.v.hi<=1) and np.all(w0.lo>0) and np.all(w0.hi<=1)): raise ValueError('g_lambda>=1 hypotheses fail')
                glmin=float((1.0+Ak.v*(Dk.v/(w0*w0)+(1.0-Dk.v))).lo)
                delta=float(np.nextafter(d0/max(glmin,1.0)*(1+1e-12),np.inf))
            else: delta=0.0
            Lam=IA(np.nextafter(x-delta,-np.inf),np.nextafter(x+delta,np.inf)) if box else IA(x,x)
            Ph=self_Phi(Lam,Dk.v); PhD=(1.0-Lam)/(Lam*2.0-1.0)+Lam
            w=Lam*2.0-1.0; PhL=-(Dk.v/(w*w))-(1.0-Dk.v)
            den=(1.0-Ak.v*PhL)
            g=(l.g+Ak.g*ex(Ph)+Dk.g*ex(Ak.v*PhD))*ex(den.inv())
            l=Dual(Lam,g); lams.append(l)
        return lams
    def path_nodes(s,j,m0bar,kind):
        """frozen integer structure of the path at node j: list of segments (start, end, nsteps); start may be 'm0'."""
        K=s.K
        if kind=='tz':
            segs=[]
            for side in (+1,-1):
                end=2.0*side
                if m0bar*side<0:   # path crosses 0 on this side
                    k1=max(1,int(np.ceil(K*abs(m0bar)/2.0))); segs.append([('m0',0.0,k1),(0.0,end,K)])
                else:
                    k1=max(1,int(np.ceil(K*(2-abs(m0bar))/2.0))); segs.append([('m0',end,k1)])
            return segs
        side=+1 if kind=='hi' else -1; Kh=s.Na//2
        return [[(2.0*side,0.0,Kh,s.ga),(0.0,-2.0*side,Kh,1)]]
    def build(s,m0d,segs,n):
        """nodes (Dual, excluding the start), node sides, step sizes (Dual), trapezoid weights (Dual, incl. start as index 0)."""
        mv=[];side=[];hs=[]
        for sg in segs:
            (a,b,k)=sg[:3]; gpow=sg[3] if len(sg)>3 else 1
            A=m0d if isinstance(a,str) else Dual.const(IA.c(np.array(a)),n)
            h=(Dual.const(IA.c(np.array(b)),n)-A)*(1.0/k)
            dirn=1.0 if b>float(A.v.mid) else -1.0
            habs=h*dirn
            if gpow!=1:
                # graded toward the start (round 15): node fractions (i/k)^gpow as rigorous intervals
                assert not isinstance(a,str) and b==0.0 and int(gpow)==gpow
            for i in range(1,k+1):
                if (i==k) and abs(b)==2.0: break        # the edge node: density 0, not needed
                if gpow!=1:
                    fi=_frac(i,k,gpow); fim=_frac(i-1,k,gpow)
                    node=A+(Dual.const(IA.c(np.array(b)),n)-A)*fi if i<k else Dual.const(IA.c(np.array(0.0)),n)
                    mv.append(node); hs.append(Dual.const(IA.c(abs(float(b)-float(a))),n)*(fi-fim))
                    sgn=np.sign(float(a)); side.append(int(sgn)); continue
                node=A+h*float(i) if not (i==k and b==0.0) else Dual.const(IA.c(np.array(0.0)),n)
                mv.append(node); hs.append(habs)
                sgn=np.sign(b) if b!=0 else (np.sign(float(A.v.mid)) if not isinstance(a,str) else np.sign(float(m0d.v.mid)))
                if b==0 and i==k: sgn=np.sign(float(A.v.mid))   # node 0 reached from A's side
                side.append(int(sgn))
            last_h=h
        return mv,side,hs,last_h
    def stage(s,Pd,sl,j,box):
        p=s.pc[j]; n=s.n
        d2,dm2=s.edges(Pd,p)
        if dm2.v.hi<0 and d2.v.lo>0: kind='tz'
        elif d2.v.hi<0: kind='hi'
        elif dm2.v.lo>0: kind='lo'
        else: raise ValueError('kind ambiguous at j=%d'%j)
        if kind=='tz':
            f=lambda mv: float(s.WG(s.PiDmid,s.slmid,IA.c(float(p.mid)),Dual.const(np.array([mv]),n))[3].v.mid[0])
            if f(1e-12)<0: a_,b_=1e-12,2-1e-9
            elif f(-1e-12)>0: a_,b_=-2+1e-9,-1e-12
            else: raise ValueError('m0 at 0')
            fa=f(a_)
            for _ in range(100):
                c_=(a_+b_)/2
                if (f(c_)<0)==(fa<0): a_=c_
                else: b_=c_
            m0=(a_+b_)/2
            dl=1e-15
            for _ in range(200):
                lo_=s.WG(Pd,sl,p,Dual.const(np.array([m0-dl]),n))[3].v.hi[0]
                hi_=s.WG(Pd,sl,p,Dual.const(np.array([m0+dl]),n))[3].v.lo[0]
                if lo_<0<hi_: break
                dl*=1.5
            else: raise ValueError('m0 bracket failed')
            M0=IA(np.array([m0-dl]),np.array([m0+dl]))
            W0,G0,D0,Dl0=s.WG(Pd,sl,p,Dual.const(M0,n))
            m0d=Dual(M0,-(Dl0.g)*ex((1.0-D0.v).inv()))[0]
            Dq=s.WG(Pd,sl,p,m0d[None] if False else Dual(IA(m0d.v.lo[None],m0d.v.hi[None]),IA(m0d.g.lo[None],m0d.g.hi[None])))[2][0]
            lam0=(1.0-Dq*2.0+(1.0+Dq*4.0-Dq*Dq*4.0).sqrt())/((1.0-Dq)*4.0)
        else:
            m0=None; m0d=None; lam0=Dual.const(IA.c(np.array(0.5)),n)
        if not hasattr(s,'segs'): s.segs={}
        if j not in s.segs: s.segs[j]=s.path_nodes(j,m0,kind)
        resP=None;resX=None
        for segs in s.segs[j]:
            mv,side,hs,_=s.build(m0d,segs,n)
            if len(mv)==0: continue          # m0 within one step of the edge: trapezoid gives 0
            mk=Dual(stack([x.v for x in mv]),stack([x.g for x in mv])); side=np.array(side)
            H=Dual(stack([x.v for x in hs]),stack([x.g for x in hs]))
            W,G,D,Dl=s._WG_split(Pd,sl,p,mk,side)
            sgnD=np.sign(Dl.v.mid)
            if not (np.all(Dl.v.lo>0) or np.all(Dl.v.hi<0)): raise ValueError('Delta sign along path j=%d'%j)
            absDl=Dl if sgnD[0]>0 else -Dl
            A=H/absDl
            lams=s.lam_path(lam0,A,D,box)
            L=Dual(stack([x.v for x in lams[1:]]),stack([x.g for x in lams[1:]]))
            dn=Dual(IA.c(2.0)-mk.v*IA.c(side.astype(float)),-(mk.g*ex(IA.c(side.astype(float)))))*0.25
            # trapezoid: start node has integrand 0 (Delta=0 or density 0); weight of node i = (h_i + h_{i+1})/2, last node: h_last/2 + (edge node has density 0 -> its own weight irrelevant)
            Hn=Dual(stack([x.v for x in hs[1:]]+[hs[-1].v]),stack([x.g for x in hs[1:]]+[hs[-1].g]))
            wts=(H+Hn)*0.5
            fP=L*Dl*dn*wts; fX=(1.0-L)*Dl*dn*wts
            sP=fP.sum(0); sX=fX.sum(0)
            resP=sP if resP is None else resP+sP; resX=sX if resX is None else resX+sX
        return resP*(-s.k*1.0), resX, kind, m0
    def _WG_split(s,Pd,sl,p,mk,side):
        parts=[]; idx=[]
        for sd in (-1,1):
            msk=(side==sd)
            if msk.any():
                ii=np.where(msk)[0]; parts.append(s.WG(Pd,sl,p,mk[ii],sd)); idx.append(ii)
        out=[]
        order=np.argsort(np.concatenate(idx))
        for q in range(4):
            lo=np.concatenate([pr[q].v.lo for pr in parts])[order]; hi=np.concatenate([pr[q].v.hi for pr in parts])[order]
            glo=np.concatenate([pr[q].g.lo for pr in parts])[order]; ghi=np.concatenate([pr[q].g.hi for pr in parts])[order]
            out.append(Dual(IA(lo,hi),IA(glo,ghi)))
        return out
    # ---------- linear part ----------
    def _wbar(s):
        """Wbar[j,:]: exact integral weights so that Pbar(p_j) = (1/(2 rho)) int_{rho(p_j-1)}^{rho(p_j+1)} Pi(y) dy = Wbar[j]@Pi."""
        n=s.n; Wl=np.zeros((n,n)); Wh=np.zeros((n,n))
        for j in range(n):
            ya=s.R*(s.pc[j]-1.0); yb=s.R*(s.pc[j]+1.0)
            acc=[IA.c(0.0)]*n
            for c in range(n-1):
                u_lo=max(float(ya.lo),float(s.pc[c].lo)); v_hi=min(float(yb.hi),float(s.pc[c+1].hi))
                if v_hi<=u_lo: continue
                u=IA(max(ya.lo,s.pc[c].lo),max(ya.hi,s.pc[c].hi)); v=IA(min(yb.lo,s.pc[c+1].lo),min(yb.hi,s.pc[c+1].hi))
                # int_u^v [Pi_c (pc1 - y) + Pi_{c+1} (y - pc)]/dp dy
                pc0=s.pc[c]; pc1=s.pc[c+1]
                w0=((pc1-u)*(pc1-u)-(pc1-v)*(pc1-v))/(s.dp*2.0)
                w1=((v-pc0)*(v-pc0)-(u-pc0)*(u-pc0))/(s.dp*2.0)
                acc[c]=acc[c]+w0; acc[c+1]=acc[c+1]+w1
            for c in range(n):
                w=acc[c]/(s.R*2.0); Wl[j,c]=w.lo; Wh[j,c]=w.hi
        s.Wbar=IA(Wl,Wh)
    # ---------- full map ----------
    def F(s,x,box=False):
        """x: IA (2n,). Returns F value IA (2n,) and Jacobian IA (2n,2n) of F = T(x) - x."""
        n=s.n; Pi=x[:n]; X=x[n:]
        Pd=s.PiD(Pi); sl=s.slopes(Pd)
        s.PiDmid=s.PiD(IA.c(Pi.mid)); s.slmid=s.slopes(s.PiDmid)
        Pu=[];Xu=[];kinds=[]
        for j in range(n):
            a,b_,kd,m0=s.stage(Pd,sl,j,box); Pu.append(a); Xu.append(b_); kinds.append(kd)
        PuV=stack([u.v for u in Pu]); PuG=stack([u.g for u in Pu]); XuV=stack([u.v for u in Xu]); XuG=stack([u.g for u in Xu])
        Wb=s.Wbar
        def mv(M,v):  # IA matrix times IA vector
            return (M*IA(v.lo[None,:],v.hi[None,:])).sum(1)
        Pbar=mv(Wb,Pi); Xbar=mv(Wb,X); p=s.pc
        Pic=s.b*Pbar+s.k*(Xbar+s.sg*Pbar+p); Xc=Xbar+s.sg*Pbar+p
        q=s.q
        FP=q*Pic+(1.0-q)*PuV-Pi; FX=q*Xc+(1.0-q)*XuV-X
        Id=IA(np.eye(n),np.eye(n))
        JPP=q*(s.b+s.k*s.sg)*Wb+(1.0-q)*PuG-Id; JPX=q*s.k*Wb
        JXP=q*s.sg*Wb+(1.0-q)*XuG; JXX=q*Wb-Id
        Fv=IA(np.concatenate([FP.lo,FX.lo]),np.concatenate([FP.hi,FX.hi]))
        J=IA(np.block([[JPP.lo,JPX.lo],[JXP.lo,JXX.lo]]),np.block([[JPP.hi,JPX.hi],[JXP.hi,JXX.hi]]))
        return Fv,J,kinds
def _frac(i,k,g):
    """(i/k)^g for integer g>=1 as a rigorous interval"""
    x=IA.c(float(i))/IA.c(float(k)); r=IA.c(1.0)
    for _ in range(int(g)): r=r*x
    return r
def self_Phi(l,D): return D*(1.0-l)/(l*2.0-1.0)-l*(1.0-D)
