# Rigorous enclosure of the CONTINUOUS map T at the nodes, applied to the certified piecewise-linear (Pi, X) of M_N
# with node play (round 14's Enc, code/r14_enc.py, extended).  For piecewise-linear Pi, the window integrals, D, Delta
# are exact; what M_N approximates is the lambda path and the m-integral.  Here, as in r14, the lambda path is
# enclosed by two-sided comparison (upper/lower solutions) plus the invariant region of Theorem N' (lambda in
# (1/2, lambda_s(running max D)]), and the m-integral by rigorous step sums.  Changes from r14:
#  - kind 'node' (Delta<0 at +2, >0 at -2): two paths, from each end into m0, started like r14's anchored paths;
#    each stops at s* = m0 -+ delta; the piece [s*, m0] is bounded by Lambda*|Delta|max*dens*length.
#  - path_steps allows D>1 and D straddling 1 within a step: Delta on a step is enclosed by the Taylor form
#    Delta(u)+[0,h](1-D_step), intersected from both ends (r14 used monotonicity, valid for D<1 only).
#  - lamstar(D) = lambda_s(D) is evaluated in the stable form 2D/(2D-1+sqrt(1+4D-4D^2)) (no 0/0 at D=1),
#    in interval arithmetic at the endpoints (it is increasing in D).
#  - the anchored start bound of r14 uses (2l-1)l' <= D(1-l)/|Delta| (D<=1); for D>1 the extra term
#    (D-1) l (2l-1) is added, and Cb = Dbar/2 + (Dbar-1)+ Lam(2Lam-1) <= 1 is checked so r14's bound still holds.
import sys,json,time,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r13_ia import IA,Dual,_up,_dn,stack
from r13_solve import qof
import r14_enc
from r14_enc import Enc
from node_disc import NodeDisc
INF=np.inf
def lamstar(D):
    def f(d):
        d=IA.c(np.asarray(d,float)); return (d*2.0)/(d*2.0-1.0+(1.0+d*4.0-d*d*4.0).sqrt())
    lo=f(D.lo).lo; hi=f(D.hi).hi
    return IA(np.asarray(lo),np.asarray(hi))
r14_enc.lamstar=lamstar
class NodeEnc(Enc):
    DELTA=1e-8
    def kind(s,p):
        M=s.M; G2=M.interp(s.Pd,s.D1(M.R*(p+1.0))).v; Gm2=M.interp(s.Pd,s.D1(M.R*(p-1.0))).v
        d2=1.0-G2*M.bk; dm2=-1.0-Gm2*M.bk
        if d2.hi<0 and dm2.lo>0: return 'node'
        return Enc.kind(s,p)
    def m0node(s,p):
        def dl(mv): return float(s.WGs(p,s.D1(np.array([mv])),1 if mv>=0 else -1)[1].mid[0])
        a,b=-2+1e-9,2-1e-9
        for _ in range(100):
            c=(a+b)/2
            if dl(c)>0: a=c
            else: b=c
        m0=(a+b)/2; d=1e-15
        for _ in range(200):
            lo,hi=m0-d,m0+d
            if lo!=0 and hi!=0:
                L=s.WGs(p,s.D1(np.array([lo])),1 if lo>0 else -1)[1].lo[0]; H=s.WGs(p,s.D1(np.array([hi])),1 if hi>0 else -1)[1].hi[0]
                if L>0>H: return IA(np.array(lo),np.array(hi))
            d*=1.5
        raise ValueError('node m0 bracket')
    def path_steps(s,p,segs,S,g):
        """segs: (a,b,gmode) with gmode 'start' (grade toward a), 'end' (toward b) or None.  Points exact floats."""
        Hl=[];Hh=[];Dv=[];Dlv=[];dens=[];Ilist=[];SF=[]
        for (a,b,gm) in segs:
            if abs(a)==2: a=a*(1-s.EPS/2)
            if abs(b)==2: b=b*(1-s.EPS/2)
            u=np.arange(1,S+1)/S
            fr=u**g if gm=='start' else (1-(1-u)**g if gm=='end' else u)
            pts=a+(b-a)*fr; pts[-1]=b
            prev=np.concatenate([[a],pts[:-1]])
            lo=np.minimum(prev,pts); hi=np.maximum(prev,pts)
            h=_up(hi-lo); Hl.append(_dn(hi-lo)); Hh.append(h)
            sd=int(np.sign(0.5*(lo[0]+hi[0])))
            if sd>0 and lo.min()<0 or sd<0 and hi.max()>0: raise ValueError('step crosses 0')
            ends=np.concatenate([[a],pts])
            De,Dle=s.WGs(p,s.D1(IA(ends,ends)),sd)
            far=np.maximum(np.abs(lo),np.abs(hi)); Lip=_up(s.UpsA/(s.psis_lo*_dn(2-far)))
            wid=_up(Lip*h*0.5)
            D=IA(_dn(np.minimum(De.lo[:-1],De.lo[1:])-wid),_up(np.maximum(De.hi[:-1],De.hi[1:])+wid))
            D=IA(np.maximum(D.lo,s.Dglob.lo),np.minimum(D.hi,s.Dglob.hi))
            # value of Delta at the lower-m end (A) and upper-m end (B) of each step
            up_=pts>=prev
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
        cat=lambda L: IA(np.concatenate([x.lo for x in L]),np.concatenate([x.hi for x in L]))
        return np.concatenate(Hl),np.concatenate(Hh),cat(Dv),cat(Dlv),cat(dens),cat(Ilist),np.concatenate(SF)
    def node(s,j,S,g,p=None):
        M=s.M; p=M.pc[j] if p is None else p; kd=s.kind(p)
        if kd!='node':
            if kd=='tz': raise ValueError('tz prior: not expected at D>1 points')
            # anchored: r14's construction, through our path_steps
            e=2.0 if kd=='hi' else -2.0
            segs=[(e,0.0,'start'),(0.0,-e,None)]
            start=s.anchor_start(p,e)
            res=[('an',)+tuple(s.path_steps(p,segs,S,g))]
            return kd,start,res
        M0=s.m0node(p); s.m0s[j]=M0; res=[]
        dl=s.DELTA
        for e in (2.0,-2.0):
            sstar=float(M0.hi)+dl if e>0 else float(M0.lo)-dl
            if sstar*e>0: segs=[(e,e/2,'start'),(e/2,sstar,'end')]
            else: segs=[(e,0.0,'start'),(0.0,sstar,'end')]
            res.append(('an',)+tuple(s.path_steps(p,segs,S,g)))
            s.tails.setdefault(j,[]).append((sstar,M0,e))
        return 'node',s.anchor_start(p,2.0,both=True),res
    def anchor_start(s,p,e,both=False):
        M=s.M; out=[]
        for ee in ((2.0,-2.0) if both else (e,)):
            G=M.interp(s.Pd,s.D1(M.R*(p+(1.0 if ee>0 else -1.0)))).v; De=(IA.c(ee/2)-G*M.bk)
            dmin=float(_dn(min(abs(float(De.lo)),abs(float(De.hi)))-s.EPS))
            if dmin<=0: raise ValueError('anchor Delta')
            out.append(_up(0.5+_up(np.sqrt(_up(s.EPS/dmin)))))
        return IA(np.array([0.5]),np.array([max(out)]))
    def run(s,S=2000,g=3):
        s.m0s={}; s.tails={}
        Dbar=float(s.Dglob.hi); Lam=float(lamstar(IA(np.array(Dbar),np.array(Dbar))).hi)
        Cb=Dbar/2+max(Dbar-1,0)*Lam*(2*Lam-1)
        if not Cb<=1: raise ValueError('start bound constant Cb>1')
        R=Enc.run(s,S,g)
        # tails [s*, m0] of node paths: |lam Delta dens| <= Lam * |Delta|max * 1/2, length <= |s*-m0|
        M=s.M; mx=float(max(abs(1-s.Dglob.lo),abs(s.Dglob.hi-1)))
        TP=R['TP']; TX=R['TX']; addP=np.zeros(s.n); addX=np.zeros(s.n)
        for j,lst in s.tails.items():
            for (sstar,M0,e) in lst:
                Ls=_up(max(abs(sstar-float(M0.lo)),abs(sstar-float(M0.hi))))
                Ds=s.WGs(M.pc[j],s.D1(IA(np.array([sstar]),np.array([sstar]))),1 if sstar>0 else -1)[1]
                Dmax=_up(max(abs(float(Ds.lo[0])),abs(float(Ds.hi[0])))+Ls*mx)
                t=_up(max(Lam,1.0)*Dmax*0.5*Ls*1.01)
                addP[j]+=t; addX[j]+=t
        q=M.q
        wP=_up(float((q*0.0+1.0-q).hi)*float(M.k.hi)*addP); wX=_up(float((1.0-q).hi)*addX)
        TP=TP+IA(-wP,wP); TX=TX+IA(-wX,wX)
        R.update(TP=TP,TX=TX,dP=TP-s.Pi,dX=TX-s.X,Cb=Cb,Lam=Lam)
        return R
if __name__=='__main__':
    rho,f,Np,K,S=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); g=float(sys.argv[6]) if len(sys.argv)>6 else 3
    import os; GA=int(os.environ.get('GA','1')); tag='' if GA==1 else '_g%d'%GA
    M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=Np,K=K,Na=2*K+1,ga=GA)
    x=np.load('nodeN_x_%g_%g_%d_%d%s.npy'%(rho,f,Np,K,tag)); t=time.time()
    E=NodeEnc(M,x); R=E.run(S,g)
    absmax=lambda v: float(np.maximum(np.abs(v.lo),np.abs(v.hi)).max()); width=lambda v: float((v.hi-v.lo).max())
    o=dict(ga=GA,rho=rho,f=f,Np=Np,K=K,S=S,g=g,secs=round(time.time()-t),defect_P=absmax(R['dP']),defect_X=absmax(R['dX']),width_P=width(R['dP']),width_X=width(R['dX']),
           max_lam_width=R['max_lam_width'],kinds=R['kinds'],Cb=R['Cb'],Lam=R['Lam'],
           defect_mid_P=float(np.abs(0.5*(R['dP'].lo+R['dP'].hi)).max()),defect_mid_X=float(np.abs(0.5*(R['dX'].lo+R['dX'].hi)).max()))
    print(json.dumps(o),flush=True)
    o['dP_lo']=R['dP'].lo.tolist(); o['dP_hi']=R['dP'].hi.tolist(); o['dX_lo']=R['dX'].lo.tolist(); o['dX_hi']=R['dX'].hi.tolist()
    json.dump(o,open('node_enc_%g_%g_%d_%d_%d%s.json'%(rho,f,Np,K,S,tag),'w'),indent=1)
