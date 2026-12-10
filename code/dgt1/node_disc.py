# Model M_N (code/project/r13_disc.py), extended to node play (D>1 at the zero m0 of Delta).
# At a prior p where Delta<0 at m=+2 and >0 at m=-2 (d2<0<dm2), D1 play is the pair of full-information branches
# from both ends into the node m0 (Theorem N').  Each branch: lambda starts at 1/2 (=a/(1+a), a=1) at the end
# and is stepped by implicit Euler toward m0, exactly as r13's anchored paths; K uniform steps from +-2 to m0
# (node positions depend smoothly on m0); the node m0 itself carries integrand 0 and is not used.
# lam_path is generalised to D>1: the enclosure of the implicit-Euler root needs g_lambda = 1 - A Phi_lambda >= 1,
# i.e. A>=0 and Phi_lambda<=0 on the enclosure box, which is now checked directly (r13 checked D<=1, w<=1, which
# implies it).  Everything else (window integrals, Wbar, F, Krawczyk) is r13's code unchanged.
import numpy as np, sys
sys.path.insert(0,'../project')
from r13_ia import IA, Dual, ex, stack
from r13_disc import Disc, self_Phi
def PhiL(L,D):   # dPhi/dlambda for Phi=D(1-l)/(2l-1)-l(1-D)
    w=L*2.0-1.0; return -(D/(w*w))-(1.0-D)
class NodeDisc(Disc):
    def lam_path(s,lam0,A,D,box):
        lams=[lam0]; l=lam0
        for k in range(A.v.lo.shape[0]):
            Ak=A[k]; Dk=D[k]
            lm=float(l.v.mid); a=float(Ak.v.mid); dd=float(Dk.v.mid)
            g=lambda x: x-lm-a*(dd*(1-x)/(2*x-1)-x*(1-dd))
            if dd>1: hi_=0.5*(1+np.sqrt(dd/(dd-1)))*(1-1e-12)   # Phi_lambda<0 on (1/2, hi_)
            else:   # D<=1: Phi_lambda<0 for every lambda>1/2; expand until g>0
                hi_=1.0-1e-15
                while not g(hi_)>0 and hi_<1e6: hi_*=1.5
            if not g(hi_)>0: raise ValueError('no root below lambda_c at step %d'%k)
            lo_=0.5+1e-15
            for _ in range(200):
                mid=(lo_+hi_)/2
                if g(mid)<0: lo_=mid
                else: hi_=mid
            x=(lo_+hi_)/2
            if box:
                Gx=IA.c(x)-l.v-Ak.v*self_Phi(IA.c(x),Dk.v)
                d0=float(np.nextafter(max(abs(Gx.lo),abs(Gx.hi)),np.inf))
                if x-d0<=0.5: raise ValueError('lambda enclosure reaches 1/2')
                L0=IA(x-d0,x+d0)
                # g' = 1 - A Phi_lambda >= 1 on L0 needs A>=0 and Phi_lambda<=0 on L0 (for every D in the box)
                if not (np.all(Ak.v.lo>=0) and np.all(PhiL(L0,Dk.v).hi<=0)): raise ValueError('g_lambda>=1 hypotheses fail')
                glmin=float((1.0-Ak.v*PhiL(L0,Dk.v)).lo)
                delta=float(np.nextafter(d0/max(glmin,1.0)*(1+1e-12),np.inf))
            else: delta=0.0
            Lam=IA(np.nextafter(x-delta,-np.inf),np.nextafter(x+delta,np.inf)) if box else IA(x,x)
            Ph=self_Phi(Lam,Dk.v); PhD=(1.0-Lam)/(Lam*2.0-1.0)+Lam
            PhLam=PhiL(Lam,Dk.v); den=(1.0-Ak.v*PhLam)
            gg=(l.g+Ak.g*ex(Ph)+Dk.g*ex(Ak.v*PhD))*ex(den.inv())
            l=Dual(Lam,gg); lams.append(l)
        return lams
    def _m0_node(s,Pd,sl,p,n):
        """zero of the decreasing Dl between -2 and 2, rigorous bracket, Dual with implicit derivative."""
        f=lambda mv,side: float(s.WG(s.PiDmid,s.slmid,IA.c(float(p.mid)),Dual.const(np.array([mv]),n),side)[3].v.mid[0])
        def fz(mv): return f(mv,1 if mv>=0 else -1)
        a_,b_=-2+1e-9,2-1e-9
        if not (fz(a_)>0 and fz(b_)<0): raise ValueError('node: Delta not + at -2 and - at +2')
        for _ in range(100):
            c_=(a_+b_)/2
            if fz(c_)>0: a_=c_
            else: b_=c_
        m0=(a_+b_)/2
        sd=lambda v: 1 if v>0 else -1
        dl=1e-15
        for _ in range(200):
            lo_m,hi_m=m0-dl,m0+dl
            if lo_m==0 or hi_m==0: dl*=1.5; continue
            left=s.WG(Pd,sl,p,Dual.const(np.array([lo_m]),n),sd(lo_m))[3].v.lo[0]
            right=s.WG(Pd,sl,p,Dual.const(np.array([hi_m]),n),sd(hi_m))[3].v.hi[0]
            if left>0>right: break
            dl*=1.5
        else: raise ValueError('node m0 bracket failed')
        if lo_m*hi_m>0:
            M0=IA(np.array([lo_m]),np.array([hi_m])); side=sd(m0)
            W0,G0,D0,Dl0=s.WG(Pd,sl,p,Dual.const(M0,n),side)
            s.m0_straddle=False
        else:
            # m0 bracket straddles 0 (symmetric prior): hull of the two one-sided formulas, which agree at m=0
            # (G, W continuous there); the hull encloses the Clarke derivative used by the mean-value form.
            A_=s.WG(Pd,sl,p,Dual.const(IA(np.array([lo_m]),np.array([0.0])),n),-1)
            B_=s.WG(Pd,sl,p,Dual.const(IA(np.array([0.0]),np.array([hi_m])),n),1)
            D0=Dual(A_[2].v.hull(B_[2].v),A_[2].g.hull(B_[2].g)); Dl0=Dual(A_[3].v.hull(B_[3].v),A_[3].g.hull(B_[3].g))
            M0=IA(np.array([lo_m]),np.array([hi_m])); side=None; s.m0_straddle=True
            z=Dual.const(np.array([0.0]),n)
            s.jump0=float(abs(s.WG(Pd,sl,p,z,1)[3].v.mid[0]-s.WG(Pd,sl,p,z,-1)[3].v.mid[0]))
        if not np.all(D0.v.lo>1): raise ValueError('node: D at m0 not > 1')
        m0d=Dual(M0,-(Dl0.g)*ex((1.0-D0.v).inv()))[0]
        Dq=D0[0] if side is None else s.WG(Pd,sl,p,Dual(IA(m0d.v.lo[None],m0d.v.hi[None]),IA(m0d.g.lo[None],m0d.g.hi[None])),side)[2][0]
        return m0,m0d,Dq
    def stage(s,Pd,sl,j,box):
        p=s.pc[j]; n=s.n
        d2,dm2=s.edges(Pd,p)
        if d2.v.hi<0 and dm2.v.lo>0: return s._node_stage(Pd,sl,j,p,n,box)
        return Disc.stage(s,Pd,sl,j,box)
    def _node_stage(s,Pd,sl,j,p,n,box):
        """Node play on FIXED path nodes m_i=-2+i h, h=4/(2K+1), i=1..2K (0 is never a node).  The + branch runs from
        m=2 down to the smallest node above m0, the - branch from -2 up to the largest node below m0.  Trapezoid
        weights h, except the node next to m0: (h + its distance to m0)/2 (integrand 0 at m0 and at the ends).
        m0 enters only through those two weights, so its 1/(D-1) sensitivity is not amplified."""
        m0,m0d,Dq=s._m0_node(Pd,sl,p,n)
        if not hasattr(s,'node_info'): s.node_info={}
        s.node_info[j]=dict(m0=m0,m0_w=float(m0d.v.hi-m0d.v.lo),D_lo=float(Dq.v.lo),D_hi=float(Dq.v.hi))
        lam0=Dual.const(IA.c(np.array(0.5)),n); Nn=2*s.K+1; h=4.0/Nn
        grid=[-2.0+i*h for i in range(1,Nn)]
        up=[g for g in grid if g>m0]; dn=[g for g in grid if g<m0]
        if not (m0d.v.hi<min(up) and m0d.v.lo>max(dn)): raise ValueError('m0 enclosure reaches a path node')
        resP=None; resX=None
        for side,nodes in ((+1,up[::-1]),(-1,dn)):
            m_arr=np.array(nodes); sides=np.where(m_arr>0,1,-1)
            mk=Dual.const(IA.c(m_arr),n)
            hD=Dual.const(IA.c(np.full(len(nodes),h)),n)
            W,G,D,Dl=s._WG_split(Pd,sl,p,mk,sides)
            if side==1 and not np.all(Dl.v.hi<0): raise ValueError('Delta not <0 on (m0,2) j=%d'%j)
            if side==-1 and not np.all(Dl.v.lo>0): raise ValueError('Delta not >0 on (-2,m0) j=%d'%j)
            absDl=Dl if side==-1 else -Dl
            A=hD/absDl
            lams=s.lam_path(lam0,A,D,box)
            L=Dual(stack([x.v for x in lams[1:]]),stack([x.g for x in lams[1:]]))
            sd=IA.c(sides.astype(float))
            dnsty=Dual.const(IA.c(2.0)-IA.c(m_arr)*sd,n)*0.25
            last=Dual.const(IA.c(np.array(nodes[-1])),n)
            hf=(last-m0d)*float(side)                                     # distance of the last node to m0 (>0)
            wl=(hD[-1]+hf)*0.5
            wts=Dual(stack([hD.v[k] for k in range(len(nodes)-1)]+[wl.v]),stack([hD.g[k] for k in range(len(nodes)-1)]+[wl.g]))
            fP=L*Dl*dnsty*wts; fX=(1.0-L)*Dl*dnsty*wts
            sP=fP.sum(0); sX=fX.sum(0)
            resP=sP if resP is None else resP+sP; resX=sX if resX is None else resX+sX
            if not hasattr(s,'node_lam'): s.node_lam={}
            s.node_lam[(j,side)]=(float(L.v.lo.min()),float(L.v.hi.max()))
        return resP*(-s.k*1.0), resX, 'node', m0
