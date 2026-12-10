# Parallel version of node_enc.NodeEnc.run: the path sums EP[j], EX[j] of each prior are independent, so the priors are
# split over worker processes (fork) and the results are combined exactly as r14_enc.Enc.run + NodeEnc.run combine them.
# Same rigorous enclosure as NodeEnc.run (same code paths, same rounding); only the loop over priors is distributed.
# Usage: python3 par_enc.py rho f Np K S xfile [nproc]   ->  writes par_enc_<tag>_<S>.json with dP, dX lo/hi
import sys,json,time,os,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from multiprocessing import Pool
from r13_ia import IA,_up,_dn,stack
from r13_solve import qof
from node_disc import NodeDisc
from node_enc import NodeEnc,lamstar
G={}
def part(args):
    js,S,g=args; s=NodeEnc(G['M'],G['x']); s.m0s={}; s.tails={}
    M=s.M; n=s.n; groups={}; kinds={}
    for j in js:
        kd,start,res=s.node(j,S,g); kinds[j]=kd
        for (pk,Hl,Hh,D,Dl,dn,ID,SFl) in res:
            key=(pk,len(Hl)); L0=float(start.lo[0]); U0=float(start.hi[0])
            groups.setdefault(key,[]).append((j,Hl,Hh,D.lo,D.hi,Dl.lo,Dl.hi,dn.lo,dn.hi,ID.lo,ID.hi,SFl,L0,U0))
    EP={j:IA.c(0.0) for j in js}; EX={j:IA.c(0.0) for j in js}; maxw=0.0
    for key,rows in groups.items():
        st=[np.stack([r[k] for r in rows]) for k in range(1,12)]
        L0=np.array([r[12] for r in rows]); U0=np.array([r[13] for r in rows])
        aP,aX,mw=s.run_paths(st,L0,U0,np.full(len(rows),key[0]=='tz')); maxw=max(maxw,mw)
        for t,r in enumerate(rows): EP[r[0]]=EP[r[0]]+aP[t]; EX[r[0]]=EX[r[0]]+aX[t]
    # node tails, exactly as NodeEnc.run
    mx=float(max(abs(1-s.Dglob.lo),abs(s.Dglob.hi-1))); Dbar=float(s.Dglob.hi); Lam=float(lamstar(IA(np.array(Dbar),np.array(Dbar))).hi)
    add={j:0.0 for j in js}
    for j,lst in s.tails.items():
        for (sstar,M0,e) in lst:
            Ls=_up(max(abs(sstar-float(M0.lo)),abs(sstar-float(M0.hi))))
            Ds=s.WGs(M.pc[j],s.D1(IA(np.array([sstar]),np.array([sstar]))),1 if sstar>0 else -1)[1]
            Dmax=_up(max(abs(float(Ds.lo[0])),abs(float(Ds.hi[0])))+Ls*mx)
            add[j]+=_up(max(Lam,1.0)*Dmax*0.5*Ls*1.01)
    f=lambda v:(np.atleast_1d(v.lo).astype(float)[0],np.atleast_1d(v.hi).astype(float)[0])
    return {j:(f(EP[j]),f(EX[j]),add[j],kinds[j]) for j in js},maxw
def run(M,x,S,g=3,nproc=4):
    G['M']=M; G['x']=x; s=NodeEnc(M,x); n=s.n
    Dbar=float(s.Dglob.hi); Lam=float(lamstar(IA(np.array(Dbar),np.array(Dbar))).hi)
    Cb=Dbar/2+max(Dbar-1,0)*Lam*(2*Lam-1)
    if not Cb<=1: raise ValueError('start bound constant Cb>1')
    chunks=[list(range(i,n,nproc)) for i in range(nproc)]
    with Pool(nproc) as P: outs=P.map(part,[(c,S,g) for c in chunks])
    R={}; maxw=0.0
    for o,mw in outs: R.update(o); maxw=max(maxw,mw)
    EP=stack([IA(np.array(R[j][0][0]),np.array(R[j][0][1])) for j in range(n)]); EX=stack([IA(np.array(R[j][1][0]),np.array(R[j][1][1])) for j in range(n)])
    addP=np.array([R[j][2] for j in range(n)]); addX=addP.copy(); kinds=''.join(R[j][3][0] for j in range(n))
    # r14_enc.Enc.run's combination
    Dmax=float(_up(1.0+float((M.bk*IA.c(float(np.abs(s.Pi.lo).max()))).hi)))
    t=_up(2*Dmax*s.EPS*s.EPS/8*(1+1e-12)); EP=EP+IA(-t,t); EX=EX+IA(-t,t)
    Pu=EP*(-1.0)*M.k; Xu=EX
    Wb=M.Wbar; mv=lambda Mx,v:(Mx*IA(v.lo[None,:],v.hi[None,:])).sum(1)
    Pbar=mv(Wb,s.Pi); Xbar=mv(Wb,s.X)
    Xc=Xbar+M.sg*Pbar+M.pc; Pic=M.b*Pbar+M.k*Xc; q=M.q
    TP=q*Pic+(1.0-q)*Pu; TX=q*Xc+(1.0-q)*Xu
    # NodeEnc.run's tail widening
    wP=_up(float((q*0.0+1.0-q).hi)*float(M.k.hi)*addP); wX=_up(float((1.0-q).hi)*addX)
    TP=TP+IA(-wP,wP); TX=TX+IA(-wX,wX)
    return dict(TP=TP,TX=TX,dP=TP-s.Pi,dX=TX-s.X,Cb=Cb,Lam=Lam,kinds=kinds,max_lam_width=maxw)
if __name__=='__main__':
    rho,f,Np,K,S=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); xfile=sys.argv[6]; nproc=int(sys.argv[7]) if len(sys.argv)>7 else 4
    M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(xfile); t=time.time()
    R=run(M,x,S,3,nproc)
    o=dict(rho=rho,f=f,Np=Np,K=K,S=S,x=xfile,secs=round(time.time()-t),kinds=R['kinds'],max_lam_width=R['max_lam_width'],
           dP_lo=R['dP'].lo.tolist(),dP_hi=R['dP'].hi.tolist(),dX_lo=R['dX'].lo.tolist(),dX_hi=R['dX'].hi.tolist())
    w=lambda v: float((v.hi-v.lo).max()); m=lambda v: float(np.abs(0.5*(v.lo+v.hi)).max())
    print(json.dumps(dict(S=S,secs=o['secs'],width_P=w(R['dP']),width_X=w(R['dX']),mid_P=m(R['dP']),mid_X=m(R['dX']))),flush=True)
    json.dump(o,open('par_enc_%s_%d.json'%(os.path.basename(xfile).replace('.npy',''),S),'w'),indent=1)
