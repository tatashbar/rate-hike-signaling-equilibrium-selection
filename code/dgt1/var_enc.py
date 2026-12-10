# Rigorous enclosure of the JACOBIAN of the continuous (semi-discrete) map T~ over a box B of (Pi, X),
# for the D>1 cases (path kinds: anchored 'l'/'h' and 'node'; no saddle starts).
#
# Facts used (all for Pi, X piecewise linear on the p-grid, as in r13/r14):
#  (F1) For fixed (p, m), W, G, D, Delta are AFFINE in Pi (window integrals of the interpolant), so
#       D_k(m) = dD/dPi_k and Delta_k(m) = dDelta/dPi_k do not depend on Pi; X enters T~ only linearly (Wbar).
#  (F2) Along a path (parameter t = |m - m_start|), lambda' = Phi(lambda, D(m)) / |Delta(m)|.  At fixed m,
#       mu_k = d lambda / d Pi_k solves the linear ODE   mu' = a (mu - q_k),
#         a   = Phi_lambda/|Delta| = -den / (w^2 |Delta|) <= 0,  w = 2 lambda - 1,  den = D + (1-D) w^2 > 0,
#         q_k = alpha D_k - beta Delta_k / Delta,
#         alpha = Phi_D/(-Phi_lambda) = w[(1-lambda) + lambda w]/den,  beta = Phi/(-Phi_lambda) = w[D(1-lambda) - lambda(1-D) w]/den.
#       (q is regular at w = 0, where Phi and Phi_lambda blow up.)  den > 0 holds on lambda's invariant region
#       (lambda < lambda_s(D) when D>1).
#  (F3) Variation of constants on a step [t0, t1]: mu(t1) = E mu(t0) + (1-E) qbar with E = exp(int a) in
#       [exp(a_lo h_hi), exp(a_hi h_lo)] subset [0,1] and qbar a weighted mean of q over the step, so qbar in Q
#       (the step enclosure of q).  mu(t1) is multilinear in (E, mu0, qbar): its range is attained at the 8 corners.
#       For t inside the step, mu(t) in hull(mu0, Q).  At an anchored start (lambda = 1/2 at m = +-2), int a = -inf,
#       so mu at the first path point lies in the q-enclosure of the initial piece (bounded crudely, see start_mu).
#  (F4) d/dPi_k int lambda Delta dens dm = int (mu_k Delta + lambda Delta_k) dens dm on fixed-endpoint pieces; the
#       moving-end pieces (node tails [s*, m0(y)], edge tails) are bounded over the whole box by r14/node_enc's
#       zeroth-order tail bounds and enter the Brouwer/Krawczyk test as an additive set (see kraw_cont.py).
#  The step integrals are first order: int_step f in H * f(step box).
import sys,json,time,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r13_ia import IA,Dual,_up,_dn,stack,ex
from r13_solve import qof
import r14_enc
from r14_enc import Enc
from node_enc import NodeEnc,lamstar
from node_disc import NodeDisc
INF=np.inf
def iexp_up(x):  # upper bound of exp(x), x float array (<=0)
    return np.minimum(_up(_up(np.exp(x))*(1+4e-16)),1.0)
def iexp_dn(x):
    with np.errstate(over='ignore',invalid='ignore'):
        v=np.where(np.isfinite(x),_dn(_dn(np.exp(x))*(1-4e-16)),0.0)
    return np.maximum(v,0.0)
class VarEnc(NodeEnc):
    def __init__(s,M,x,r):
        """box: Pi in x[:n] +- r[:n], X in x[n:] +- r[n:] (r array or scalar)."""
        n=M.n; r=np.broadcast_to(np.asarray(r,float),(2*n,))
        Enc.__init__(s,M,x)                       # point quantities, then widen to the box
        Pi=IA(_dn(np.asarray(x[:n],float)-r[:n]),_up(np.asarray(x[:n],float)+r[:n])); s.Pi=Pi
        s.X=IA(_dn(np.asarray(x[n:],float)-r[n:]),_up(np.asarray(x[n:],float)+r[n:]))
        z=np.zeros((n,1)); s.Pd=Dual(Pi,IA(z,z)); s.sl=M.slopes(s.Pd)
        sl=s.sl.v; ds=sl[1:]-sl[:-1]
        s.UpsA=float(_up(np.maximum(np.abs(ds.lo),np.abs(ds.hi)).sum()*(1+4*n*2.2e-16)))
        s.Dglob=IA.c(0.5)+IA(np.array(float(sl.lo.min())),np.array(float(sl.hi.max())))/(M.psis*2.0)
        e=np.eye(n); s.PdV=Dual(Pi,IA(e,e)); s.slV=M.slopes(s.PdV)
    # ---- record step geometry alongside node_enc's path_steps ----
    def path_steps(s,p,segs,S,g):
        out=NodeEnc.path_steps(s,p,segs,S,g)
        LO=[];HI=[];SD=[];DIR=[]
        for (a,b,gm) in segs:
            if abs(a)==2: a=a*(1-s.EPS/2)
            if abs(b)==2: b=b*(1-s.EPS/2)
            u=np.arange(1,S+1)/S
            fr=u**g if gm=='start' else (1-(1-u)**g if gm=='end' else u)
            pts=a+(b-a)*fr; pts[-1]=b
            prev=np.concatenate([[a],pts[:-1]])
            lo=np.minimum(prev,pts); hi=np.maximum(prev,pts); sd=int(np.sign(0.5*(lo[0]+hi[0])))
            LO.append(lo); HI.append(hi); SD.append(np.full(S,sd))
        s._geom.append((np.concatenate(LO),np.concatenate(HI),np.concatenate(SD)))
        return out
    def node(s,j,S,g,p=None):
        s._geom=[]; kd,start,res=NodeEnc.node(s,j,S,g,p); return kd,start,res,s._geom
    # ---- mean-value enclosure of D_k, Delta_k over steps: f([a,b]) in f(c) + [-r,r] f'([a,b]) ----
    def dgrads_m(s,p,mI,side):
        """m-derivatives of D_k(m) and Delta_k(m) over the m-intervals mI (IA, shape (N,)): IA (N,n) each.
        W_k = (seg_{k-1} - seg_k)/dp, D_k = bk R W_k/2; Delta_k = -bk G_k with
        side +1: G_k = phi_k((m-1+p)R) + W_k (2-m) R/2,   side -1: G_k = phi_k((m+1+p)R) - W_k (2+m) R/2.
        sig_i = clip01(u_i), u_i = (c_i - m)/(2-m), c_i = pc_i/R - p + 1 (side +1);  u_i = (c_i' + m)/(2+m), c_i' = -pc_i/R + p + 1 (side -1).
        clip01 is Lipschitz; at a possible kink the derivative is hulled with 0 (Clarke)."""
        M=s.M; n=s.n; R=M.R; dp=M.dp
        mm=IA(mI.lo[:,None],mI.hi[:,None])
        pcl=IA(M.pc.lo[None,:],M.pc.hi[None,:])
        if side==1:
            c=pcl/R-p+1.0; u=(c-mm)/(2.0-mm); du=(c-2.0)/((2.0-mm)*(2.0-mm))
        else:
            c=-(pcl/R)+p+1.0; u=(c+mm)/(2.0+mm); du=(2.0-c)/((2.0+mm)*(2.0+mm))
        inside=(u.lo>0)&(u.hi<1); out=(u.hi<=0)|(u.lo>=1)
        sg=IA(np.clip(u.lo,0,1),np.clip(u.hi,0,1))
        dF=(1.0-sg)*du*2.0
        dF=IA(np.where(inside,dF.lo,np.where(out,0.0,np.minimum(dF.lo,0.0))),np.where(inside,dF.hi,np.where(out,0.0,np.maximum(dF.hi,0.0))))
        Fs=sg*2.0-sg*sg
        if side==1: seg=Fs[:,1:]-Fs[:,:-1]; dseg=dF[:,1:]-dF[:,:-1]
        else: seg=Fs[:,:-1]-Fs[:,1:]; dseg=dF[:,:-1]-dF[:,1:]
        N=mI.lo.shape[0]; z=np.zeros((N,1))
        pad=lambda A: (IA(np.concatenate([z,A.lo],1),np.concatenate([z,A.hi],1)),IA(np.concatenate([A.lo,z],1),np.concatenate([A.hi,z],1)))
        a1,a2=pad(seg); Wk=(a1-a2)/dp
        b1,b2=pad(dseg); dWk=(b1-b2)/dp
        dDk=dWk*(M.bk*R/2.0)
        # hat-function derivative of the interpolation term, hull over the cells the point interval meets
        y=(mm+(p+(-1.0 if side==1 else 1.0)))*R
        dpf=float(dp.mid); Pb=float(M.Pb.mid)
        c0=np.clip(np.floor((y.lo[:,0]+Pb)/dpf-1e-7).astype(int),0,n-2); c1=np.clip(np.floor((y.hi[:,0]+Pb)/dpf+1e-7).astype(int),0,n-2)
        if np.any(c1-c0>2): raise ValueError('step meets >3 cells')
        idv=1.0/dpf
        plo=None
        rows=np.arange(N)
        for d in range(int((c1-c0).max())+1):
            cc=np.minimum(c0+d,c1)
            v=np.zeros((N,n)); v[rows,cc]=-idv; v[rows,cc+1]=idv
            plo=v.copy() if plo is None else np.minimum(plo,v)
            phi=v.copy() if d==0 else np.maximum(phi,v)
        dphi=IA(_dn(plo*(1+1e-15)),_up(phi*(1+1e-15)))*R
        if side==1: dG=dphi+dWk*(2.0-mm)*(R/2.0)-Wk*(R/2.0)
        else: dG=dphi-dWk*(2.0+mm)*(R/2.0)-Wk*(R/2.0)
        dLk=dG*(-1.0)*M.bk
        return dDk,dLk
    def grads(s,p,lo,hi,sd,chunk=1500):
        M=s.M; n=s.n; N=len(lo)
        Dk_lo=np.empty((N,n));Dk_hi=np.empty((N,n));Lk_lo=np.empty((N,n));Lk_hi=np.empty((N,n))
        for side in (1,-1):
            idx=np.where(sd==side)[0]
            for c0 in range(0,len(idx),chunk):
                ii=idx[c0:c0+chunk]
                mc=0.5*(lo[ii]+hi[ii]); rr=_up(np.maximum(mc-lo[ii],hi[ii]-mc))
                W,G,D,Dl=M.WG(s.PdV,s.slV,p,Dual.const(IA(mc,mc),n),side)
                dD,dL=s.dgrads_m(p,IA(lo[ii],hi[ii]),side)
                R_=IA(-rr[:,None],rr[:,None])
                Dk=D.g+R_*dD; Lk=Dl.g+R_*dL
                # also intersect with the plain interval evaluation (both are valid enclosures)
                W2,G2,D2,Dl2=M.WG(s.PdV,s.slV,p,Dual.const(IA(lo[ii],hi[ii]),n),side)
                Dk_lo[ii]=np.maximum(Dk.lo,D2.g.lo); Dk_hi[ii]=np.minimum(Dk.hi,D2.g.hi)
                Lk_lo[ii]=np.maximum(Lk.lo,Dl2.g.lo); Lk_hi[ii]=np.minimum(Lk.hi,Dl2.g.hi)
        return IA(Dk_lo,Dk_hi),IA(Lk_lo,Lk_hi)
    # ---- lambda comparison (r14 run_paths) keeping the per-step lambda enclosure ----
    def run_paths_lam(s,steps,L0,U0):
        Hl,Hh,Dlo,Dhi,Alo,Ahi,dlo,dhi,IDlo,IDhi,SFa=steps
        P,N=Hl.shape; L=L0.copy(); U=U0.copy()
        rmaxD=np.full(P,-INF); LL=np.empty((P,N)); UU=np.empty((P,N))
        accP=IA(np.zeros(P),np.zeros(P)); accX=IA(np.zeros(P),np.zeros(P))
        for i in range(N):
            Dl_=Dlo[:,i]; Dh_=Dhi[:,i]
            absA=IA(np.where(Alo[:,i]>0,Alo[:,i],np.where(Ahi[:,i]<0,-Ahi[:,i],0.0)),np.maximum(np.abs(Alo[:,i]),np.abs(Ahi[:,i])))
            cl=_dn(1.0/absA.hi); ch=np.where(absA.lo>0,_up(1.0/np.where(absA.lo>0,absA.lo,1.0)),INF)
            hl=Hl[:,i]; hh=Hh[:,i]
            lsH=lamstar(IA(Dh_,Dh_)); lsL=lamstar(IA(Dl_,Dl_))
            with np.errstate(divide='ignore',invalid='ignore'):
                ph=r14_enc.Phi(IA.c(np.maximum(U,np.nextafter(0.5,1))),IA.c(Dh_))
            inc=ph.lo>=0; dec=ph.hi<=0
            ue=np.where(np.isfinite(ch),(IA.c(U)+IA.c(hh)*IA.c(ch)*ph).hi,INF)
            Uc=np.where(inc,np.minimum(ue,lsH.hi),np.where(dec,Enc.iroot_upper(U,hl*cl,Dh_,lsH.lo),np.maximum(U,lsH.hi)))
            half=L<=0.5
            with np.errstate(divide='ignore',invalid='ignore'):
                pl=r14_enc.Phi(IA.c(np.where(half,0.75,L)),IA.c(Dl_))
            incL=half|(pl.lo>=0); decL=(~half)&(pl.hi<=0)
            le=np.where(np.isfinite(ch),(IA.c(np.where(half,0.75,L))+IA.c(hh)*IA.c(np.where(np.isfinite(ch),ch,0))*pl).lo,-INF)
            Lc=np.where(incL,Enc.iroot_lower(L,hl*cl,Dl_,lsL.hi),np.where(decL,np.maximum(le,lsL.lo),np.minimum(L,lsL.lo)))
            rmaxD=np.maximum(rmaxD,Dh_)
            Ihi=lamstar(IA(rmaxD,rmaxD)).hi; Ilo=0.5
            lamlo=np.maximum(np.minimum(L,Lc),Ilo); lamhi=np.minimum(np.maximum(U,Uc),Ihi)
            L=np.maximum(Lc,Ilo); U=np.minimum(Uc,Ihi)
            LL[:,i]=lamlo; UU[:,i]=lamhi
            Lam=IA(lamlo,lamhi); f=IA(Alo[:,i],Ahi[:,i])*IA(dlo[:,i],dhi[:,i])
            H=IA(hl,hh); ID=IA(IDlo[:,i],IDhi[:,i]); sf=SFa[:,i]
            tP=Lam*ID; tX=(1.0-Lam)*ID; uP=Lam*f*H; uX=(1.0-Lam)*f*H
            accP=accP+IA(np.where(sf,tP.lo,uP.lo),np.where(sf,tP.hi,uP.hi)); accX=accX+IA(np.where(sf,tX.lo,uX.lo),np.where(sf,tX.hi,uX.hi))
        return accP,accX,LL,UU
    # ---- crude bound on mu at the first path point (anchored start) ----
    def start_mu(s,p,e,lam_hi):
        """|mu_k| at m = e(1-EPS/2): mu lies in the q-enclosure over [e(1-EPS/2), e] (F3, int a = -inf).
        |q_k| <= w (|D_k| (1+w)/den + |Delta_k| Cb2/(den |Delta|)), with |D_k| <= bk R/dp, |Delta_k| <= bk(1 + 4R/dp),
        den >= min(D, 1) (w<=1 and D in Dglob), Cb2 = max(D,1) bound on |D(1-l) - l(1-D) w|, |Delta| >= dmin."""
        M=s.M
        G=M.interp(s.Pd,s.D1(M.R*(p+(1.0 if e>0 else -1.0)))).v; De=(IA.c(e/2)-G*M.bk)
        dmin=float(_dn(min(abs(float(De.lo)),abs(float(De.hi)))-s.EPS))
        w=_up(2*(lam_hi-0.5)); bk=float(M.bk.hi); R=float(M.R.hi); dp=float(M.dp.lo)
        Bd=_up(bk*R/dp); Bl=_up(bk*(1+4*R/dp))
        Dlo=float(s.Dglob.lo); Dhi=float(s.Dglob.hi); den=_dn(min(Dlo,1.0)) if Dhi>1 else _dn(Dlo)
        if Dhi>1: den=_dn(min(Dlo, Dhi-(Dhi-1)*w*w))
        Cb2=_up(max(Dhi,1.0)*(1+w))
        return _up(w*(Bd*(1+w)/den+Bl*Cb2/(den*dmin))*1.01)
    # ---- mu recursion and Jacobian integrals for one group of paths (same length) ----
    def mu_paths(s,rows,LL,UU,gk):
        """rows: per path (Hl,Hh,D,Dl,dens); gk: per path (Dk IA (N,n), Lk IA (N,n), mu0 bound).  Vectorized over paths."""
        n=s.n; P=len(rows); N=LL.shape[1]
        Hl=np.stack([r[0] for r in rows]); Hh=np.stack([r[1] for r in rows])
        Dlo=np.stack([r[2].lo for r in rows]); Dhi=np.stack([r[2].hi for r in rows])
        Alo=np.stack([r[3].lo for r in rows]); Ahi=np.stack([r[3].hi for r in rows])
        dnlo=np.stack([r[4].lo for r in rows]); dnhi=np.stack([r[4].hi for r in rows])
        Dk=IA(np.stack([g[0].lo for g in gk]),np.stack([g[0].hi for g in gk]))   # (P,N,n)
        Lk=IA(np.stack([g[1].lo for g in gk]),np.stack([g[1].hi for g in gk]))
        m0=np.array([g[2] for g in gk])
        mu=IA(-np.repeat(m0[:,None],n,1),np.repeat(m0[:,None],n,1))
        JP=IA(np.zeros((P,n)),np.zeros((P,n))); JX=IA(np.zeros((P,n)),np.zeros((P,n)))
        maxmu=0.0; nzero=0
        for i in range(N):
            Lam=IA(LL[:,i],UU[:,i]); D=IA(Dlo[:,i],Dhi[:,i]); Dl=IA(Alo[:,i],Ahi[:,i])
            w=Lam*2.0-1.0; w=IA(np.maximum(w.lo,0.0),w.hi)
            den=D+(1.0-D)*w*w
            if np.any(den.lo<=0): raise ValueError('den<=0')
            alpha=w*((1.0-Lam)+Lam*w)/den
            beta=w*(D*(1.0-Lam)-Lam*(1.0-D)*w)/den
            absD=IA(np.where(Dl.lo>0,Dl.lo,np.where(Dl.hi<0,-Dl.hi,0.0)),np.maximum(np.abs(Dl.lo),np.abs(Dl.hi)))
            zero=absD.lo<=0
            if np.any(zero):
                nzero+=int(zero.sum())
            Dli=IA(np.where(zero,1.0,Dl.lo),np.where(zero,1.0,Dl.hi))          # placeholder where Delta may vanish
            Dk_i=Dk[:,i,:]; Lk_i=Lk[:,i,:]
            q=ex(alpha)*Dk_i-ex(beta)*Lk_i*ex(Dli.inv())
            q=IA(np.where(zero[:,None],-INF,q.lo),np.where(zero[:,None],INF,q.hi))
            # a = -den/(w^2|Delta|): a_hi = -den_lo/(w_hi^2 |Delta|_hi), a_lo = -den_hi/(w_lo^2 |Delta|_lo)
            a_hi=-_dn(den.lo/_up(_up(w.hi*w.hi)*absD.hi))
            with np.errstate(divide='ignore',invalid='ignore'):
                a_lo=np.where((w.lo>0)&(absD.lo>0),-_up(den.hi/_dn(_dn(w.lo*w.lo)*absD.lo)),-INF)
            Elo=iexp_dn(a_lo*Hh[:,i]); Ehi=iexp_up(a_hi*Hl[:,i])
            # corners of q + E (mu0 - q)
            cands_lo=[];cands_hi=[]
            for E in (Elo,Ehi):
                Ei=IA(E,E)
                for m_ in (mu.lo,mu.hi):
                    for q_ in (q.lo,q.hi):
                        with np.errstate(invalid='ignore'):
                            v=IA(q_,q_)+ex(Ei)*(IA(m_,m_)-IA(q_,q_))
                        cands_lo.append(v.lo); cands_hi.append(v.hi)
            lo_=np.nanmin(np.stack(cands_lo[:4]),0); hi_=np.nanmax(np.stack(cands_hi[:4]),0)   # placeholder, replaced below
            # mu(t1): corners with E in {Elo, Ehi};  mu(t), t inside the step: E(t) in [Elo, 1] -> corners with E in {Elo, 1}
            lo1=np.nanmin(np.stack(cands_lo),0); hi1=np.nanmax(np.stack(cands_hi),0)
            lo_s=np.minimum(np.nanmin(np.stack(cands_lo[:4]),0),mu.lo); hi_s=np.maximum(np.nanmax(np.stack(cands_hi[:4]),0),mu.hi)
            mus=IA(lo_s,hi_s)     # mu inside the step (E=1 corners are mu0 itself)
            lo_,hi_=lo1,hi1
            mu=IA(lo_,hi_)
            if not np.all(np.isfinite(mu.lo)&np.isfinite(mu.hi)): raise ValueError('mu unbounded at step %d'%i)
            maxmu=max(maxmu,float(np.maximum(np.abs(mu.lo),np.abs(mu.hi)).max()))
            H=IA(Hl[:,i],Hh[:,i]); dn=IA(dnlo[:,i],dnhi[:,i]); Hd=ex(H*dn)
            muD=mus*ex(Dl)
            JP=JP+(muD+ex(Lam)*Lk_i)*Hd
            JX=JX+((-muD)+ex(1.0-Lam)*Lk_i)*Hd
        return JP,JX,maxmu,nzero
    def run_jac(s,S=2000,g=3,verbose=True):
        M=s.M; n=s.n; s.m0s={}; s.tails={}
        Dbar=float(s.Dglob.hi); Lam=float(lamstar(IA(np.array(Dbar),np.array(Dbar))).hi)
        Cb=Dbar/2+max(Dbar-1,0)*Lam*(2*Lam-1)
        if not Cb<=1: raise ValueError('start bound constant Cb>1')
        groups={}; kinds=[]
        only=getattr(s,'only',None)
        for j in range(n):
            if only is not None and j not in only: kinds.append('-'); continue
            kd,start,res,geom=s.node(j,S,g); kinds.append(kd)
            ends=(2.0,-2.0) if kd=='node' else ((2.0,) if kd=='hi' else (-2.0,))
            for t,((pk,Hl,Hh,D,Dl,dn,ID,SFl),(lo,hi,sd)) in enumerate(zip(res,geom)):
                key=len(Hl); e=ends[t]
                groups.setdefault(key,[]).append(dict(j=j,e=e,Hl=Hl,Hh=Hh,D=D,Dl=Dl,dn=dn,ID=ID,SF=SFl,L0=float(start.lo[0]),U0=float(start.hi[0]),lo=lo,hi=hi,sd=sd))
        JEP=[None]*n; JEX=[None]*n; EP=[IA.c(0.0)]*n; EX=[IA.c(0.0)]*n
        info=dict(maxmu=0.0,nzero=0)
        for key,rows in groups.items():
            st=[np.stack([getattr(r[k],'lo',r[k]) if k in ('D','Dl','dn','ID') else r[k] for r in rows]) for k in ('Hl','Hh')]
            st=[np.stack([r['Hl'] for r in rows]),np.stack([r['Hh'] for r in rows]),np.stack([r['D'].lo for r in rows]),np.stack([r['D'].hi for r in rows]),
                np.stack([r['Dl'].lo for r in rows]),np.stack([r['Dl'].hi for r in rows]),np.stack([r['dn'].lo for r in rows]),np.stack([r['dn'].hi for r in rows]),
                np.stack([r['ID'].lo for r in rows]),np.stack([r['ID'].hi for r in rows]),np.stack([r['SF'] for r in rows])]
            L0=np.array([r['L0'] for r in rows]); U0=np.array([r['U0'] for r in rows])
            t0=time.time(); aP,aX,LL,UU=s.run_paths_lam(st,L0,U0)
            if verbose: print(' lambda paths: %d rows x %d steps, max lam width %.2e (%.0fs)'%(len(rows),key,float((UU-LL).max()),time.time()-t0),flush=True)
            gk=[]; t0=time.time()
            for t,r in enumerate(rows):
                Dk,Lk=s.grads(M.pc[r['j']],r['lo'],r['hi'],r['sd'])
                gk.append((Dk,Lk,s.start_mu(M.pc[r['j']],r['e'],r['U0'])))
            if verbose: print(' gradients over steps (%.0fs)'%(time.time()-t0),flush=True)
            t0=time.time()
            JP,JX,mm,nz=s.mu_paths([(r['Hl'],r['Hh'],r['D'],r['Dl'],r['dn']) for r in rows],LL,UU,gk)
            if verbose: print(' mu paths (%.0fs), max|mu| %.3g, steps with Delta possibly 0: %d'%(time.time()-t0,mm,nz),flush=True)
            info['maxmu']=max(info['maxmu'],mm); info['nzero']+=nz
            for t,r in enumerate(rows):
                j=r['j']
                JEP[j]=JP[t] if JEP[j] is None else JEP[j]+JP[t]; JEX[j]=JX[t] if JEX[j] is None else JEX[j]+JX[t]
                EP[j]=EP[j]+aP[t]; EX[j]=EX[j]+aX[t]
        zr=IA(np.zeros(n),np.zeros(n))
        JEP=stack([v if v is not None else zr for v in JEP]); JEX=stack([v if v is not None else zr for v in JEX])
        q=M.q; Wb=M.Wbar
        JPP=q*(M.b+M.k*M.sg)*Wb+(1.0-q)*(-1.0)*M.k*JEP; JPX=q*M.k*Wb
        JXP=q*M.sg*Wb+(1.0-q)*JEX; JXX=q*Wb
        DT=IA(np.block([[JPP.lo,JPX.lo],[JXP.lo,JXX.lo]]),np.block([[JPP.hi,JPX.hi],[JXP.hi,JXX.hi]]))
        # zeroth-order bound, valid for every y in the box, on the pieces left out of the fixed-endpoint main part:
        # node tails [s*, m0(y)] (node_enc's bound, with the box M0 and box Delta(s*)) and the edge tails |m| in [2-EPS, 2]
        mx=float(max(abs(1-s.Dglob.lo),abs(s.Dglob.hi-1)))
        addP=np.zeros(n); addX=np.zeros(n)
        for j,lst in s.tails.items():
            for (sstar,M0,e) in lst:
                Ls=_up(max(abs(sstar-float(M0.lo)),abs(sstar-float(M0.hi))))
                Ds=s.WGs(M.pc[j],s.D1(IA(np.array([sstar]),np.array([sstar]))),1 if sstar>0 else -1)[1]
                mxj=min(mx,s.local_mx(j,sstar,M0)) if hasattr(s,'local_mx') else mx   # |dDelta/dm| = |1-D| on [s*, m0]
                Dm=_up(max(abs(float(Ds.lo[0])),abs(float(Ds.hi[0])))+Ls*mxj)
                t=_up(max(Lam,1.0)*Dm*0.5*Ls*1.01); addP[j]+=t; addX[j]+=t
        Dmax=float(_up(1.0+float((M.bk*IA.c(float(np.abs(s.Pi.lo).max()+np.abs(s.Pi.hi).max()))).hi)))
        te=_up(2*Dmax*s.EPS*s.EPS/8*(1+1e-12)); addP+=te; addX+=te
        qh=float((1.0-q).hi); tail=np.concatenate([_up(qh*float(M.k.hi)*addP*(1+1e-12)),_up(qh*addX*(1+1e-12))])
        info.update(kinds=''.join(k[0] for k in kinds),Cb=Cb,tail_max=float(tail.max()))
        s.tail=tail
        return DT,info
if __name__=='__main__':
    rho,f,Np,K,S=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); r=float(sys.argv[6]) if len(sys.argv)>6 else 0.0
    M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=Np,K=K,Na=2*K+1)
    x=np.load('nodeN_x_%g_%g_%d_%d.npy'%(rho,f,Np,K)); t=time.time()
    V=VarEnc(M,x,r); DT,info=V.run_jac(S)
    n=M.n; Id=np.eye(2*n)
    Fv,J,_=M.F(IA.c(x)); JN=J.mid+Id     # M_N's DT at xhat
    wid=float((DT.hi-DT.lo).sum(1).max()); diff=float(np.maximum(np.abs(DT.lo-JN),np.abs(DT.hi-JN)).sum(1).max())
    dmid=float(np.abs(0.5*(DT.lo+DT.hi)-JN).sum(1).max())
    o=dict(rho=rho,f=f,Np=Np,K=K,S=S,r=r,secs=round(time.time()-t),width_rowsum=wid,sup_DT_minus_JN_rowsum=diff,mid_minus_JN_rowsum=dmid,**info)
    print(json.dumps(o),flush=True)
    np.save('varenc_DT_%g_%g_%d_%d_%d_%g.npy'%(rho,f,Np,K,S,r),np.stack([DT.lo,DT.hi]))
    json.dump(o,open('varenc_%g_%g_%d_%d_%d_%g.json'%(rho,f,Np,K,S,r),'w'),indent=1)
