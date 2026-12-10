# Second-order rigorous enclosure of the semi-discrete map T~ (same model and same certified first-order code as
# node_enc.NodeEnc / r14_enc.Enc; this file only ADDS tighter enclosures and intersects them with the old ones).
# Additions, per path step [lo, hi] (start point a = the step's first point in path direction, u = |m - a| in [0, h]):
#  (1) D'(m) over the step, from the exact formula D = 1/2 + (bk R / 2) W(m), W = sum_k sl_k seg_k(m),
#      seg_k from F(sigma) = 2 sigma - sigma^2 with sigma = clip01((c_k -+ m)/(2 -+ m)); dF/dm = F'(sigma) sigma' where
#      unclipped, 0 where clipped, hull of both where the step crosses a clip point.  Then D(m) in D(a) + sdir[0,h] D'.
#  (2) Taylor step for lambda (1-D ODE, flow order-preserving, so the end bounds are propagated as points):
#      lam(a+h) in lam(a) + h f(lam(a), D(a), Delta(a)) + h^2/2 lam''(box), f = Phi/|Delta|,
#      lam'' = sdir [Phi_D D'/|Delta| - Phi sgn(Delta)(1-D)/Delta^2] + Phi_lam Phi/Delta^2, over the old step box.
#  (3) step integral: int lam g = lam(a) * int g + int (lam - lam(a)) g in [L,U]*ID + f(box) * K,
#      K = int u Delta dens dm (Delta = Delta(a) + sdir u (1 - D(xi)), dens = (2 - m sd)/4 > 0), valid when g has one sign.
# Every new bound is intersected with the old one, so the result is never wider than node_enc's.
import sys,json,time,numpy as np
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__))   # code/dgt1/semidisc; imports from here, ../ (code/dgt1) and ../../project
sys.path[:0]=[HERE,_os.path.join(HERE,'..'),_os.path.join(HERE,'..','..','project')]
def _in(fn):
    """Input file: looked up in this folder, then in code/dgt1, then as given."""
    for d in (HERE,_os.path.join(HERE,'..')):
        if _os.path.exists(_os.path.join(d,fn)): return _os.path.join(d,fn)
    return fn
def _out(fn): return _os.path.join(HERE,fn)   # outputs go to this folder
from fractions import Fraction as Fr
from r13_ia import IA,_up,_dn,stack
from r13_solve import qof
import r14_enc
from r14_enc import Phi,lamstar,INF
from node_enc import NodeEnc
def isect(a,b): return IA(np.maximum(a.lo,b.lo),np.minimum(a.hi,b.hi))
def bc(x,shape_axis):   # IA broadcast helper
    return IA(np.expand_dims(x.lo,shape_axis),np.expand_dims(x.hi,shape_axis))
class Enc2(NodeEnc):
    def Dprime(s,p,lo,hi,sd):
        M=s.M; p=IA.c(p); mI=IA(np.asarray(lo,float)[:,None],np.asarray(hi,float)[:,None])
        pc=IA(M.pc.lo[None,:],M.pc.hi[None,:])
        if sd>0:
            c=pc/M.R-p+1.0; den=IA.c(2.0)-mI; u=(c-mI)/den; du=(c-2.0)/(den*den)
        else:
            c=-(pc/M.R)+p+1.0; den=IA.c(2.0)+mI; u=(c+mI)/den; du=(IA.c(2.0)-c)/(den*den)
        cl=IA(np.clip(u.lo,0,1),np.clip(u.hi,0,1)); dF=(IA.c(2.0)-cl*2.0)*du
        inside=(u.lo>=0)&(u.hi<=1); out=(u.hi<=0)|(u.lo>=1)
        lo_=np.where(inside,dF.lo,np.where(out,0.0,np.minimum(dF.lo,0.0))); hi_=np.where(inside,dF.hi,np.where(out,0.0,np.maximum(dF.hi,0.0)))
        dF=IA(lo_,hi_)
        sl=s.sl.v; slb=IA(sl.lo[None,:],sl.hi[None,:])
        dseg=(dF[:,1:] if False else IA(dF.lo[:,1:],dF.hi[:,1:]))-IA(dF.lo[:,:-1],dF.hi[:,:-1])
        if sd<0: dseg=-dseg
        Wp=(dseg*slb).sum(1)
        return Wp*(M.bk*M.R/2.0)
    def path_steps(s,p,segs,S,g):
        Hl=[];Hh=[];Dv=[];Dlv=[];dens=[];Ilist=[];SF=[];DSv=[];ASv=[];Dpv=[];Kv=[];sdv=[]
        for (a,b,gm) in segs:
            if abs(a)==2: a=a*(1-s.EPS/2)
            if abs(b)==2: b=b*(1-s.EPS/2)
            u=np.arange(1,S+1)/S
            fr=u**g if gm=='start' else (1-(1-u)**g if gm=='end' else u)
            pts=a+(b-a)*fr; pts[-1]=b
            prev=np.concatenate([[a],pts[:-1]])
            lo=np.minimum(prev,pts); hi=np.maximum(prev,pts)
            h=_up(hi-lo); hl=_dn(hi-lo); Hl.append(hl); Hh.append(h)
            sd=int(np.sign(0.5*(lo[0]+hi[0])))
            if sd>0 and lo.min()<0 or sd<0 and hi.max()>0: raise ValueError('step crosses 0')
            ends=np.concatenate([[a],pts])
            De,Dle=s.WGs(p,s.D1(IA(ends,ends)),sd)
            far=np.maximum(np.abs(lo),np.abs(hi)); Lip=_up(s.UpsA/(s.psis_lo*_dn(2-far)))
            wid=_up(Lip*h*0.5)
            D=IA(_dn(np.minimum(De.lo[:-1],De.lo[1:])-wid),_up(np.maximum(De.hi[:-1],De.hi[1:])+wid))
            D=IA(np.maximum(D.lo,s.Dglob.lo),np.minimum(D.hi,s.Dglob.hi))
            up_=pts>=prev; sdir=np.where(up_,1.0,-1.0)
            # (1) D' and the Taylor form of D over the step
            Dp=s.Dprime(p,lo,hi,sd)
            DS=IA(De.lo[:-1],De.hi[:-1]); AS=IA(Dle.lo[:-1],Dle.hi[:-1])
            U0h=IA(np.where(up_,0.0,-h),np.where(up_,h,0.0))       # m - a over the step
            D=isect(D,DS+U0h*Dp)
            if np.any(D.lo>D.hi): raise ValueError('empty D intersection')
            DlA=IA(np.where(up_,Dle.lo[:-1],Dle.lo[1:]),np.where(up_,Dle.hi[:-1],Dle.hi[1:]))
            DlB=IA(np.where(up_,Dle.lo[1:],Dle.lo[:-1]),np.where(up_,Dle.hi[1:],Dle.hi[:-1]))
            om=1.0-D; H0=IA(np.zeros_like(h),h)
            e1=DlA+H0*om; e2=DlB-H0*om
            Dl_=IA(np.maximum(e1.lo,e2.lo),np.minimum(e1.hi,e2.hi))
            Dv.append(D); Dlv.append(Dl_)
            mI=IA(lo,hi); dens.append(((IA.c(2.0)-mI*float(sd))*0.25))
            A=IA(lo,lo); B=IA(hi,hi); L_=B-A; c=float(sd)
            I0=(L_*2.0-(B*B-A*A)*(c*0.5))*0.25
            I1=(L_*L_*(IA.c(2.0)-A*c)*0.5-L_*L_*L_*(c/3.0))*0.25
            sf=(Dl_.lo>0)|(Dl_.hi<0)
            Ilist.append(DlA*I0+om*I1); SF.append(sf)
            # (3) K = int_step u Delta dens, u = |m - a|
            HI=IA(hl,h); d0=(IA.c(2.0)-IA(prev,prev)*float(sd))*0.25; c1=sdir*float(sd)*0.25
            H2=HI*HI; H3=H2*HI; H4=H3*HI
            K=AS*(d0*H2*0.5-IA(c1,c1)*H3*(1.0/3.0))+IA(sdir,sdir)*om*(d0*H3*(1.0/3.0)-IA(c1,c1)*H4*0.25)
            DSv.append(DS); ASv.append(AS); Dpv.append(Dp); Kv.append(K); sdv.append(sdir)
        cat=lambda L: IA(np.concatenate([x.lo for x in L]),np.concatenate([x.hi for x in L]))
        return (np.concatenate(Hl),np.concatenate(Hh),cat(Dv),cat(Dlv),cat(dens),cat(Ilist),np.concatenate(SF),
                cat(DSv),cat(ASv),cat(Dpv),cat(Kv),np.concatenate(sdv))
    def run_paths2(s,st,L0,U0,tz,taylor=True):
        Hl,Hh,Dlo,Dhi,Alo,Ahi,dlo,dhi,IDlo,IDhi,SFa,DSlo,DShi,ASlo,AShi,Dplo,Dphi,Klo,Khi,SDa=st
        P,N=Hl.shape; L=L0.copy(); U=U0.copy()
        rminD=np.full(P,INF); rmaxD=np.full(P,-INF)
        accP=IA(np.zeros(P),np.zeros(P)); accX=IA(np.zeros(P),np.zeros(P)); maxw=0.0; ntay=0
        for i in range(N):
            Dl_=Dlo[:,i]; Dh_=Dhi[:,i]
            absA=IA(np.where(Alo[:,i]>0,Alo[:,i],np.where(Ahi[:,i]<0,-Ahi[:,i],0.0)),np.maximum(np.abs(Alo[:,i]),np.abs(Ahi[:,i])))
            cl=_dn(1.0/absA.hi); ch=np.where(absA.lo>0,_up(1.0/np.where(absA.lo>0,absA.lo,1.0)),INF)
            hl=Hl[:,i]; hh=Hh[:,i]
            lsH=lamstar(IA(Dh_,Dh_)); lsL=lamstar(IA(Dl_,Dl_))
            with np.errstate(divide='ignore',invalid='ignore'):
                ph=Phi(IA.c(np.maximum(U,np.nextafter(0.5,1))),IA.c(Dh_))
            inc=ph.lo>=0; dec=ph.hi<=0
            ue=np.where(np.isfinite(ch),(IA.c(U)+IA.c(hh)*IA.c(ch)*ph).hi,INF)
            Uc_inc=np.minimum(ue,lsH.hi)
            Uc_dec=s.iroot_upper(U,hl*cl,Dh_,lsH.lo)
            Uc=np.where(inc,Uc_inc,np.where(dec,Uc_dec,np.maximum(U,lsH.hi)))
            half=L<=0.5
            with np.errstate(divide='ignore',invalid='ignore'):
                pl=Phi(IA.c(np.where(half,0.75,L)),IA.c(Dl_))
            incL=half|(pl.lo>=0); decL=(~half)&(pl.hi<=0)
            le=np.where(np.isfinite(ch),(IA.c(np.where(half,0.75,L))+IA.c(hh)*IA.c(np.where(np.isfinite(ch),ch,0))*pl).lo,-INF)
            Lc_dec=np.maximum(le,lsL.lo)
            Lc_inc=s.iroot_lower(L,hl*cl,Dl_,lsL.hi)
            Lc=np.where(incL,Lc_inc,np.where(decL,Lc_dec,np.minimum(L,lsL.lo)))
            rminD=np.minimum(rminD,Dl_); rmaxD=np.maximum(rmaxD,Dh_)
            Ihi=lamstar(IA(rmaxD,rmaxD)).hi
            Ilo=np.where(tz,lamstar(IA(rminD,rminD)).lo,0.5)
            lamlo=np.maximum(np.minimum(L,Lc),Ilo); lamhi=np.minimum(np.maximum(U,Uc),Ihi)
            sf=SFa[:,i]
            Lam=IA(lamlo,lamhi); f=IA(Alo[:,i],Ahi[:,i])*IA(dlo[:,i],dhi[:,i])
            H=IA(hl,hh); ID=IA(IDlo[:,i],IDhi[:,i])
            tP=Lam*ID; tX=(1.0-Lam)*ID; uP=Lam*f*H; uX=(1.0-Lam)*f*H
            cP=IA(np.where(sf,tP.lo,uP.lo),np.where(sf,tP.hi,uP.hi)); cX=IA(np.where(sf,tX.lo,uX.lo),np.where(sf,tX.hi,uX.hi))
            if taylor:
                ok=sf&(lamlo>0.5+1e-9)&np.isfinite(ch)
                if np.any(ok):
                    with np.errstate(all='ignore'):
                        k=np.where(ok)[0]
                        Db=IA(Dl_[k],Dh_[k]); Ab=IA(Alo[k,i],Ahi[k,i]); sg=np.sign(Ab.mid); Aabs=Ab*sg
                        Lb=IA(lamlo[k],lamhi[k]); tl=Lb*2.0-1.0
                        PhiB=Db*(1.0-Lb)/tl-Lb*(1.0-Db)
                        PhiD=(1.0-Lb)/tl+Lb
                        PhiL=-(Db/(tl*tl))-(1.0-Db)
                        Dp=IA(Dplo[k,i],Dphi[k,i]); sdir=SDa[k,i]
                        fbox=PhiB/Aabs
                        lpp=(PhiD*Dp/Aabs-PhiB*(1.0-Db)*sg/(Ab*Ab))*sdir+PhiL*PhiB/(Ab*Ab)
                        DS=IA(DSlo[k,i],DShi[k,i]); AS=IA(ASlo[k,i],AShi[k,i])*sg
                        Hk=IA(hl[k],hh[k]); H2h=Hk*Hk*0.5
                        def endb(l0):
                            lI=IA(l0,l0); return lI+Hk*((DS*(1.0-lI)/(lI*2.0-1.0)-lI*(1.0-DS))/AS)+H2h*lpp
                        Ut=endb(U[k]).hi; Lt=endb(L[k]).lo
                        good=np.isfinite(Ut)&np.isfinite(Lt)&(U[k]>0.5)&(L[k]>0.5)&(AS.lo>0)
                        Uc[k]=np.where(good,np.minimum(Uc[k],Ut),Uc[k]); Lc[k]=np.where(good,np.maximum(Lc[k],Lt),Lc[k])
                        Kk=IA(Klo[k,i],Khi[k,i]); LU=IA(L[k],U[k])
                        tP2=LU*ID[k]+fbox*Kk if False else LU*IA(IDlo[k,i],IDhi[k,i])+fbox*Kk
                        tX2=(1.0-LU)*IA(IDlo[k,i],IDhi[k,i])-fbox*Kk
                        g2=good&np.isfinite(tP2.lo)&np.isfinite(tP2.hi)&np.isfinite(tX2.lo)&np.isfinite(tX2.hi)
                        cP.lo[k]=np.where(g2,np.maximum(cP.lo[k],tP2.lo),cP.lo[k]); cP.hi[k]=np.where(g2,np.minimum(cP.hi[k],tP2.hi),cP.hi[k])
                        cX.lo[k]=np.where(g2,np.maximum(cX.lo[k],tX2.lo),cX.lo[k]); cX.hi[k]=np.where(g2,np.minimum(cX.hi[k],tX2.hi),cX.hi[k])
                        ntay+=int(g2.sum())
            L=np.maximum(Lc,Ilo); U=np.minimum(Uc,Ihi)
            if np.any(L>U): raise ValueError('empty lambda enclosure at step %d'%i)
            maxw=max(maxw,float((U-L).max()))
            accP=accP+cP; accX=accX+cX
        s.ntay=getattr(s,'ntay',0)+ntay
        return accP,accX,maxw
    def run2(s,S=2000,g=3,taylor=True):
        M=s.M; n=s.n; s.m0s={}; s.tails={}
        Dbar=float(s.Dglob.hi); Lam=float(lamstar(IA(np.array(Dbar),np.array(Dbar))).hi)
        Cb=Dbar/2+max(Dbar-1,0)*Lam*(2*Lam-1)
        if not Cb<=1: raise ValueError('start bound constant Cb>1')
        groups={}; kinds=[]
        for j in range(n):
            kd,start,res=s.node(j,S,g); kinds.append(kd)
            for r in res:
                pk=r[0]; arrs=r[1:]; key=(pk,len(arrs[0]))
                groups.setdefault(key,[]).append((j,arrs,float(start.lo[0]),float(start.hi[0])))
        EP=[IA.c(0.0)]*n; EX=[IA.c(0.0)]*n; maxw=0.0
        for key,rows in groups.items():
            def col(t,attr=None):
                return np.stack([(getattr(r[1][t],attr) if attr else r[1][t]) for r in rows])
            st=[col(0),col(1),col(2,'lo'),col(2,'hi'),col(3,'lo'),col(3,'hi'),col(4,'lo'),col(4,'hi'),col(5,'lo'),col(5,'hi'),col(6),
                col(7,'lo'),col(7,'hi'),col(8,'lo'),col(8,'hi'),col(9,'lo'),col(9,'hi'),col(10,'lo'),col(10,'hi'),col(11)]
            L0=np.array([r[2] for r in rows]); U0=np.array([r[3] for r in rows])
            aP,aX,mw=s.run_paths2(st,L0,U0,np.full(len(rows),key[0]=='tz'),taylor); maxw=max(maxw,mw)
            for t,r in enumerate(rows): EP[r[0]]=EP[r[0]]+aP[t]; EX[r[0]]=EX[r[0]]+aX[t]
        EP=stack(EP); EX=stack(EX)
        Dmax=float(_up(1.0+float((M.bk*IA.c(float(np.abs(s.Pi.lo).max()))).hi)))
        t=_up(2*Dmax*s.EPS*s.EPS/8*(1+1e-12)); EP=EP+IA(-t,t); EX=EX+IA(-t,t)
        Pu=EP*(-1.0)*M.k; Xu=EX
        Wb=M.Wbar; mv=lambda Mx,v:(Mx*IA(v.lo[None,:],v.hi[None,:])).sum(1)
        Pbar=mv(Wb,s.Pi); Xbar=mv(Wb,s.X)
        Xc=Xbar+M.sg*Pbar+M.pc; Pic=M.b*Pbar+M.k*Xc; q=M.q
        TP=q*Pic+(1.0-q)*Pu; TX=q*Xc+(1.0-q)*Xu
        mx=float(max(abs(1-s.Dglob.lo),abs(s.Dglob.hi-1))); addP=np.zeros(n)
        for j,lst in s.tails.items():
            for (sstar,M0,e) in lst:
                Ls=_up(max(abs(sstar-float(M0.lo)),abs(sstar-float(M0.hi))))
                Ds=s.WGs(M.pc[j],s.D1(IA(np.array([sstar]),np.array([sstar]))),1 if sstar>0 else -1)[1]
                Dm=_up(max(abs(float(Ds.lo[0])),abs(float(Ds.hi[0])))+Ls*mx)
                addP[j]+=_up(max(Lam,1.0)*Dm*0.5*Ls*1.01)
        wP=_up(float((q*0.0+1.0-q).hi)*float(M.k.hi)*addP); wX=_up(float((1.0-q).hi)*addP)
        TP=TP+IA(-wP,wP); TX=TX+IA(-wX,wX)
        return dict(TP=TP,TX=TX,dP=TP-s.Pi,dX=TX-s.X,kinds=''.join(k[0] for k in kinds),max_lam_width=maxw,ntay=s.ntay)
if __name__=='__main__':
    rho,f,S=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); xfile=sys.argv[4]; tay=int(sys.argv[5]) if len(sys.argv)>5 else 1
    from node_disc import NodeDisc
    import os
    M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=31,K=321,Na=643); x=np.load(_in(xfile)); t=time.time()
    E=Enc2(M,x); R=E.run2(S,3,bool(tay))
    w=lambda v: float((v.hi-v.lo).max()); m=lambda v: float(np.abs(0.5*(v.lo+v.hi)).max())
    o=dict(rho=rho,f=f,S=S,x=xfile,taylor=tay,secs=round(time.time()-t),width_P=w(R['dP']),width_X=w(R['dX']),mid_P=m(R['dP']),mid_X=m(R['dX']),max_lam_width=R['max_lam_width'],ntay=R['ntay'])
    print(json.dumps(o),flush=True)
    o.update(dP_lo=R['dP'].lo.tolist(),dP_hi=R['dP'].hi.tolist(),dX_lo=R['dX'].lo.tolist(),dX_hi=R['dX'].hi.tolist())
    json.dump(o,open(_out('enc2_%s_%d_t%d.json'%(os.path.basename(xfile).replace('.npy',''),S,tay)),'w'),indent=1)
