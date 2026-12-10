# Round 14: rigorous enclosure of the CONTINUOUS map T at the nodes, applied to a piecewise-linear (Pi, X).
# For piecewise-linear Pi, W, G, D, Delta are exact (as in M_N). What M_N approximates is (i) the lambda path
# (implicit Euler) and (ii) the m-integral (trapezoid). Here (i) is replaced by a two-sided comparison enclosure
# (Lemma P) and (ii) by the rigorous step sum  int_a^b f in (b-a) f([a,b]).
import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA, Dual, _up, _dn, stack
from r13_disc import Disc
from r13_solve import qof
INF=np.inf
def lamstar(D):   # increasing in D; IA in, IA out (monotone => evaluate at endpoints)
    def f(d): return (1-2*d+np.sqrt(1+4*d-4*d*d))/(4*(1-d))
    lo=f(D.lo); hi=f(D.hi)
    # monotone in d, evaluated in floats: widen by 8 ulps-ish relative to cover the float evaluation error
    return IA(lo*(1-1e-14),hi*(1+1e-14))
def Phi(l,D): return D*(1.0-l)/(l*2.0-1.0)-l*(1.0-D)   # IA
def Phif(l,D): return D*(1.0-l)/(2*l-1)-l*(1-D)          # float
class Enc:
    EPS=1e-10
    def __init__(s,M,x):
        s.M=M; n=M.n; s.n=n
        Pi=IA.c(np.asarray(x[:n],float)); s.Pi=Pi; s.X=IA.c(np.asarray(x[n:],float))
        z=np.zeros((n,1)); s.Pd=Dual(Pi,IA(z,z)); s.sl=M.slopes(s.Pd)
        sl=s.sl.v; ds=sl[1:]-sl[:-1]
        s.UpsA=float(_up(np.maximum(np.abs(ds.lo),np.abs(ds.hi)).sum()*(1+4*n*2.2e-16)))   # sum |jumps of Pi'|
        s.psis_lo=float(M.psis.lo)
        s.Dglob=IA.c(0.5)+IA(np.array(float(sl.lo.min())),np.array(float(sl.hi.max())))/(M.psis*2.0)
    def D1(s,m): return Dual.const(IA.c(np.asarray(m,float)) if not isinstance(m,IA) else m,1)
    def WGs(s,p,m,side):
        W,G,D,Dl=s.M.WG(s.Pd,s.sl,p,m,side); return D.v,Dl.v
    def kind(s,p):
        M=s.M; G2=M.interp(s.Pd,s.D1(M.R*(p+1.0))).v; Gm2=M.interp(s.Pd,s.D1(M.R*(p-1.0))).v
        d2=1.0-G2*M.bk; dm2=-1.0-Gm2*M.bk
        if dm2.hi<0 and d2.lo>0: return 'tz'
        if d2.hi<0: return 'hi'
        if dm2.lo>0: return 'lo'
        raise ValueError('kind ambiguous')
    def m0(s,p):
        M=s.M
        def dl(mv):
            sd=1 if mv>0 else -1
            return float(s.WGs(p,s.D1(np.array([mv])),sd)[1].mid[0])
        if dl(1e-12)<0: a,b=1e-12,2-1e-9
        elif dl(-1e-12)>0: a,b=-2+1e-9,-1e-12
        else: raise ValueError('m0 at 0')
        fa=dl(a)
        for _ in range(100):
            c=(a+b)/2
            if (dl(c)<0)==(fa<0): a=c
            else: b=c
        m0=(a+b)/2; sd=1 if m0>0 else -1; d=1e-15
        for _ in range(200):
            lo=s.WGs(p,s.D1(np.array([m0-d])),sd)[1].hi[0]; hi=s.WGs(p,s.D1(np.array([m0+d])),sd)[1].lo[0]
            if lo<0<hi and (m0-d)*sd>0: return IA(np.array(m0-d),np.array(m0+d)),sd
            d*=1.5
        raise ValueError('m0 bracket')
    # ---- one path: list of segments (a,b,graded); a may be an IA (m0) ----
    def path_steps(s,p,segs,S,g):
        """returns per step: hlo,hhi (length bounds), D (IA), Delta (IA), dens (IA), Dstart(for tz)"""
        Hl=[];Hh=[];Dv=[];Dlv=[];dens=[];Ilist=[];SF=[]
        for (a,b,graded) in segs:
            if not isinstance(a,IA) and abs(a)==2: a=a*(1-s.EPS/2)     # anchored start moved EPS inside; see node()
            a_mid=float(a.mid) if isinstance(a,IA) else a
            fr=(np.arange(1,S+1)/S)**(g if graded else 1)
            bb=b if abs(b)<2 else b*(1-s.EPS/2)          # stop EPS short of the edge m=+-2; tail bounded crudely
            pts=a_mid+(bb-a_mid)*fr; pts[-1]=bb
            prev_lo=np.concatenate([[float(a.lo) if isinstance(a,IA) else a],pts[:-1]])
            prev_hi=np.concatenate([[float(a.hi) if isinstance(a,IA) else a],pts[:-1]])
            lo=np.minimum(prev_lo,pts); hi=np.maximum(prev_hi,pts)
            if isinstance(a,IA) and not ((pts[0]>float(a.hi)) or (pts[0]<float(a.lo))): raise ValueError('first point inside m0 box')
            # lengths |pts - prev| over the start box
            l1=np.abs(pts-prev_lo); l2=np.abs(pts-prev_hi)
            Hl.append(_dn(np.minimum(l1,l2))); Hh.append(_up(np.maximum(l1,l2)))
            mid_side=np.sign(0.5*(lo+hi)); sd=int(mid_side[0])
            if not np.all(mid_side==sd): raise ValueError('segment crosses 0')
            if sd>0 and lo.min()<0 or sd<0 and hi.max()>0: raise ValueError('step crosses 0')
            # point evaluations at the step ends (the start may be the small m0 box)
            A0=a if isinstance(a,IA) else IA.c(np.array(float(a)))
            ends=IA(np.concatenate([np.atleast_1d(A0.lo),pts]),np.concatenate([np.atleast_1d(A0.hi),pts]))
            De,Dle=s.WGs(p,s.D1(ends),sd)
            if not np.all(De.hi<1): raise ValueError('D >= 1')
            # Delta is monotone in m (dDelta/dm = 1 - D > 0): exact hull of the two ends
            Dl_=IA(np.minimum(Dle.lo[:-1],Dle.lo[1:]),np.maximum(Dle.hi[:-1],Dle.hi[1:]))
            # D: hull of ends widened by Lip*h/2, Lip = Ups_abs/(psi* (2-|m|max)); capped by D in 1/2 + [smin,smax]/(2psi*)
            far=np.maximum(np.abs(lo),np.abs(hi)); Lip=_up(s.UpsA/(s.psis_lo*_dn(2-far)))
            wid=_up(Lip*Hh[-1]*0.5)
            D=IA(_dn(np.minimum(De.lo[:-1],De.lo[1:])-wid),_up(np.maximum(De.hi[:-1],De.hi[1:])+wid))
            D=IA(np.maximum(D.lo,s.Dglob.lo),np.minimum(D.hi,s.Dglob.hi))
            Dv.append(D); Dlv.append(Dl_)
            mI=IA(lo,hi); dens.append(((IA.c(2.0)-mI*float(sd))*0.25))
            # second-order step integral of Delta*dens when Delta has one sign on the step:
            # Delta(m) in Delta(a) + (m-a)[1-Dhi, 1-Dlo] (a = lower end), dens linear >= 0, so
            # int_a^b Delta dens in Delta(a) I0 + [1-D] I1, I0 = int dens, I1 = int (m-a) dens >= 0.
            A=IA(lo,lo); B=IA(hi,hi); L_=B-A
            lowerDl=IA(np.where(pts>=np.concatenate([[float(A0.mid)],pts[:-1]]),Dle.lo[:-1],Dle.lo[1:]),
                       np.where(pts>=np.concatenate([[float(A0.mid)],pts[:-1]]),Dle.hi[:-1],Dle.hi[1:]))
            # value of Delta at the lower end of each step (the end with smaller m)
            c=float(sd)
            I0=(L_*2.0-(B*B-A*A)*(c*0.5))*0.25                     # int (2 - c m)/4
            I1=(L_*L_*(IA.c(2.0)-A*c)*0.5-L_*L_*L_*(c/3.0))*0.25   # int (m-a)(2-c m)/4 = int u(2-c a-c u)/4
            sf=(Dl_.lo>0)|(Dl_.hi<0)
            ID=lowerDl*I0+(1.0-D)*I1
            Ilist.append(ID); SF.append(sf)
        cat=lambda L: IA(np.concatenate([x.lo for x in L]),np.concatenate([x.hi for x in L]))
        return np.concatenate(Hl),np.concatenate(Hh),cat(Dv),cat(Dlv),cat(dens),cat(Ilist),np.concatenate(SF)
    @staticmethod
    def iroot_upper(u0,hc,D,lo):
        """upper bound on the root v in [lo,u0] of f(v)=v-u0-hc*Phi(v,D) (f increasing); fallback u0."""
        a=np.array(lo,float); b=np.array(u0,float).copy()
        for _ in range(60):
            c=0.5*(a+b); fc=c-u0-hc*Phif(c,D)
            a=np.where(fc<0,c,a); b=np.where(fc<0,b,c)
        v=np.minimum(_up(_up(b)),u0)
        fv=IA.c(v)-IA.c(u0)-IA.c(hc)*Phi(IA.c(v),IA.c(D))
        return np.where(fv.lo>=0,v,u0)
    @staticmethod
    def iroot_lower(u0,hc,D,hi):
        a=np.array(u0,float).copy(); a=np.where(a<=0.5,np.nextafter(0.5,1)+1e-15,a); b=np.array(hi,float)
        for _ in range(60):
            c=0.5*(a+b); fc=c-u0-hc*Phif(c,D)
            a=np.where(fc<0,c,a); b=np.where(fc<0,b,c)
        v=np.maximum(_dn(_dn(a)),u0)
        vv=np.where(v<=0.5,0.75,v)   # placeholder where invalid; masked below
        fv=IA.c(vv)-IA.c(u0)-IA.c(hc)*Phi(IA.c(vv),IA.c(D))
        return np.where((fv.hi<=0)&(v>0.5),v,u0)
    def run_paths(s,steps,L0,U0,tz):
        """vectorized over paths (rows). steps: dict of arrays (P,N). Returns integrals of lam*Delta*dens and (1-lam)*Delta*dens."""
        Hl,Hh,Dlo,Dhi,Alo,Ahi,dlo,dhi,IDlo,IDhi,SFa=steps
        P,N=Hl.shape
        L=L0.copy(); U=U0.copy()
        rminD=np.full(P,INF); rmaxD=np.full(P,-INF)
        accP=IA(np.zeros(P),np.zeros(P)); accX=IA(np.zeros(P),np.zeros(P))
        maxw=0.0
        for i in range(N):
            Dl_=Dlo[:,i]; Dh_=Dhi[:,i]
            absA=IA(np.where(Alo[:,i]>0,Alo[:,i],np.where(Ahi[:,i]<0,-Ahi[:,i],0.0)),np.maximum(np.abs(Alo[:,i]),np.abs(Ahi[:,i])))
            cl=_dn(1.0/absA.hi); ch=np.where(absA.lo>0,_up(1.0/np.where(absA.lo>0,absA.lo,1.0)),INF)
            hl=Hl[:,i]; hh=Hh[:,i]
            lsH=lamstar(IA(Dh_,Dh_)); lsL=lamstar(IA(Dl_,Dl_))
            # ---- upper comparison ----
            with np.errstate(divide='ignore',invalid='ignore'):
                ph=Phi(IA.c(np.maximum(U,np.nextafter(0.5,1))),IA.c(Dh_))
            inc=ph.lo>=0; dec=ph.hi<=0
            ue=np.where(np.isfinite(ch),(IA.c(U)+IA.c(hh)*IA.c(ch)*ph).hi,INF)
            Uc_inc=np.minimum(ue,lsH.hi)
            Uc_dec=s.iroot_upper(U,hl*cl,Dh_,lsH.lo)
            Uc=np.where(inc,Uc_inc,np.where(dec,Uc_dec,np.maximum(U,lsH.hi)))
            # ---- lower comparison ----
            half=L<=0.5
            with np.errstate(divide='ignore',invalid='ignore'):
                pl=Phi(IA.c(np.where(half,0.75,L)),IA.c(Dl_))
            incL=half|(pl.lo>=0); decL=(~half)&(pl.hi<=0)
            le=np.where(np.isfinite(ch),(IA.c(np.where(half,0.75,L))+IA.c(hh)*IA.c(np.where(np.isfinite(ch),ch,0))*pl).lo,-INF)
            Lc_dec=np.maximum(le,lsL.lo)
            Lc_inc=s.iroot_lower(L,hl*cl,Dl_,lsL.hi)
            Lc=np.where(incL,Lc_inc,np.where(decL,Lc_dec,np.minimum(L,lsL.lo)))
            # ---- invariant region (running D range) ----
            rminD=np.minimum(rminD,Dl_); rmaxD=np.maximum(rmaxD,Dh_)
            Ihi=lamstar(IA(rmaxD,rmaxD)).hi
            Ilo=np.where(tz,lamstar(IA(rminD,rminD)).lo,0.5)
            lamlo=np.maximum(np.minimum(L,Lc),Ilo); lamhi=np.minimum(np.maximum(U,Uc),Ihi)
            L=np.maximum(Lc,Ilo); U=np.minimum(Uc,Ihi)
            maxw=max(maxw,float((U-L).max()))
            Lam=IA(lamlo,lamhi); f=IA(Alo[:,i],Ahi[:,i])*IA(dlo[:,i],dhi[:,i])
            H=IA(hl,hh); ID=IA(IDlo[:,i],IDhi[:,i]); sf=SFa[:,i]
            # one sign of Delta: int lam Delta dens in Lam * int Delta dens; otherwise int f in h f([a,b])
            tP=Lam*ID; tX=(1.0-Lam)*ID; uP=Lam*f*H; uX=(1.0-Lam)*f*H
            accP=accP+IA(np.where(sf,tP.lo,uP.lo),np.where(sf,tP.hi,uP.hi)); accX=accX+IA(np.where(sf,tX.lo,uX.lo),np.where(sf,tX.hi,uX.hi))
        return accP,accX,maxw
    def node(s,j,S,g,p=None):
        M=s.M; p=M.pc[j] if p is None else p; kd=s.kind(p)
        paths=[]
        if kd=='tz':
            M0,sd=s.m0(p)
            for side in (+1,-1):
                end=2.0*side
                if sd*side<0: paths.append(('tz',[(M0,0.0,True),(0.0,end,False)]))
                else: paths.append(('tz',[(M0,end,True)]))
            Dm0,_=s.WGs(p,s.D1(IA(M0.lo[None],M0.hi[None])),sd)
            start=lamstar(IA(Dm0.lo,Dm0.hi))
        else:
            e=2.0 if kd=='hi' else -2.0
            paths.append(('an',[(e,0.0,True),(0.0,-e,False)]))
            # lambda at m = e(1-EPS/2): with d(2lam-1)^2/dt = 4(2lam-1)lam' <= 4 D(1-lam)/|Delta| <= 4/|Delta| and
            # |Delta| >= |Delta(e)| - EPS (|dDelta/dm| = 1-D <= 1), lam - 1/2 <= sqrt(EPS/delta_min) there.
            G=M.interp(s.Pd,s.D1(M.R*(p+(1.0 if e>0 else -1.0)))).v; De=(IA.c(e/2)-G*M.bk)
            dmin=float(_dn(min(abs(float(De.lo)),abs(float(De.hi)))-s.EPS))
            if dmin<=0: raise ValueError('anchor Delta')
            start=IA(np.array([0.5]),np.array([_up(0.5+_up(np.sqrt(_up(s.EPS/dmin))))]))
        res=[]
        for (pk,segs) in paths:
            # equalize step count: every segment gets S steps
            Hl,Hh,D,Dl,dn,ID,SFl=s.path_steps(p,segs,S,g)
            res.append((pk,Hl,Hh,D,Dl,dn,ID,SFl))
        return kd,start,res
    def run(s,S=2000,g=3):
        M=s.M; n=s.n; groups={}
        info=[]
        for j in range(n):
            kd,start,res=s.node(j,S,g); info.append(kd)
            for (pk,Hl,Hh,D,Dl,dn,ID,SFl) in res:
                key=(pk,len(Hl))
                L0=float(start.lo[0]); U0=float(start.hi[0])
                groups.setdefault(key,[]).append((j,Hl,Hh,D.lo,D.hi,Dl.lo,Dl.hi,dn.lo,dn.hi,ID.lo,ID.hi,SFl,L0,U0))
        EP=[IA.c(0.0)]*n; EX=[IA.c(0.0)]*n; maxw=0.0
        for key,rows in groups.items():
            st=[np.stack([r[k] for r in rows]) for k in range(1,12)]
            L0=np.array([r[12] for r in rows]); U0=np.array([r[13] for r in rows])
            aP,aX,mw=s.run_paths(st,L0,U0,np.full(len(rows),key[0]=='tz')); maxw=max(maxw,mw)
            for t,r in enumerate(rows):
                EP[r[0]]=EP[r[0]]+aP[t]; EX[r[0]]=EX[r[0]]+aX[t]
        EP=stack(EP); EX=stack(EX)
        # tails [2-EPS,2] and [-2,-2+EPS] (each path that reaches an edge; at most 2 per node):
        # |lam*Delta*dens| <= Dmax*(2-|m|)/4 with |Delta| <= 1 + (beta/kappa) max|Pi|; int = EPS^2/8
        Dmax=float(_up(1.0+float((M.bk*IA.c(float(np.abs(s.Pi.lo).max()))).hi)))
        t=_up(2*Dmax*s.EPS*s.EPS/8*(1+1e-12)); EP=EP+IA(-t,t); EX=EX+IA(-t,t)
        Pu=EP*(-1.0)*M.k; Xu=EX
        Wb=M.Wbar; mv=lambda Mx,v:(Mx*IA(v.lo[None,:],v.hi[None,:])).sum(1)
        Pbar=mv(Wb,s.Pi); Xbar=mv(Wb,s.X)
        Xc=Xbar+M.sg*Pbar+M.pc; Pic=M.b*Pbar+M.k*Xc; q=M.q
        TP=q*Pic+(1.0-q)*Pu; TX=q*Xc+(1.0-q)*Xu
        return dict(kinds=''.join(k[0] for k in info),TP=TP,TX=TX,dP=TP-s.Pi,dX=TX-s.X,max_lam_width=maxw)
def summary(R):
    dP,dX=R['dP'],R['dX']
    absmax=lambda v: float(np.maximum(np.abs(v.lo),np.abs(v.hi)).max())
    width=lambda v: float((v.hi-v.lo).max())
    return dict(defect_P=absmax(dP),defect_X=absmax(dX),width_P=width(dP),width_X=width(dX),max_lam_width=R['max_lam_width'],kinds=R['kinds'])
if __name__=='__main__':
    rho=float(sys.argv[1]); f=float(sys.argv[2]); xfile=sys.argv[3]; Np=int(sys.argv[4]); K=int(sys.argv[5]); S=int(sys.argv[6]); g=float(sys.argv[7]) if len(sys.argv)>7 else 3
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(xfile)
    t=time.time(); R=Enc(M,x).run(S,g); o=dict(rho=rho,f=f,x=xfile,S=S,g=g,secs=time.time()-t,**summary(R))
    o['dP_lo']=R['dP'].lo.tolist(); o['dP_hi']=R['dP'].hi.tolist(); o['dX_lo']=R['dX'].lo.tolist(); o['dX_hi']=R['dX'].hi.tolist()
    print(json.dumps({k:v for k,v in o.items() if not k.startswith('d') or k.startswith('defect')}),flush=True)
    json.dump(o,open('r14_enc_%s_%s_%d_%s.json'%(rho,f,S,xfile.replace('.npy','')),'w'),indent=1)
