# Round 15: the continuous-map defect between nodes, rigorously at sample points p (Theorem F at arbitrary p).
# Uses r14_enc.Enc; adds exact window means of the piecewise-linear data at arbitrary p.
import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA, Dual, _up, _dn, stack
from r13_disc import Disc
from r13_solve import qof
from r14_enc import Enc
def wmean(M,vals,p):
    """(1/(2 rho)) int_{rho(p-1)}^{rho(p+1)} PL(vals)(y) dy, exact for PL data, as an interval. vals: IA (n,)"""
    ya=M.R*(p-1.0); yb=M.R*(p+1.0); acc=IA.c(0.0)
    for c in range(M.n-1):
        pc0=M.pc[c]; pc1=M.pc[c+1]
        if float(yb.hi)<=float(pc0.lo) or float(ya.lo)>=float(pc1.hi): continue
        u=IA(max(ya.lo,pc0.lo),max(ya.hi,pc0.hi)); v=IA(min(yb.lo,pc1.lo),min(yb.hi,pc1.hi))
        w0=((pc1-u)*(pc1-u)-(pc1-v)*(pc1-v))/(M.dp*2.0); w1=((v-pc0)*(v-pc0)-(u-pc0)*(u-pc0))/(M.dp*2.0)
        acc=acc+w0*vals[c]+w1*vals[c+1]
    return acc/(M.R*2.0)
class EncP(Enc):
    def run_at(s,ps,S=1000,g=2):
        M=s.M; groups={}; info=[]; npt=len(ps)
        for j,pv in enumerate(ps):
            p=IA.c(np.array(float(pv)))
            kd,start,res=s.node(j,S,g,p=p); info.append(kd)
            for (pk,Hl,Hh,D,Dl,dn,ID,SFl) in res:
                groups.setdefault((pk,len(Hl)),[]).append((j,Hl,Hh,D.lo,D.hi,Dl.lo,Dl.hi,dn.lo,dn.hi,ID.lo,ID.hi,SFl,float(start.lo[0]),float(start.hi[0])))
        EP=[IA.c(0.0)]*npt; EX=[IA.c(0.0)]*npt
        for key,rows in groups.items():
            st=[np.stack([r[k] for r in rows]) for k in range(1,12)]
            aP,aX,mw=s.run_paths(st,np.array([r[12] for r in rows]),np.array([r[13] for r in rows]),np.full(len(rows),key[0]=='tz'))
            for t,r in enumerate(rows): EP[r[0]]=EP[r[0]]+aP[t]; EX[r[0]]=EX[r[0]]+aX[t]
        EP=stack(EP); EX=stack(EX)
        Dmax=float(_up(1.0+float((M.bk*IA.c(float(np.abs(s.Pi.lo).max()))).hi)))
        t=_up(2*Dmax*s.EPS*s.EPS/8*(1+1e-12)); EP=EP+IA(-t,t); EX=EX+IA(-t,t)
        Pu=EP*(-1.0)*M.k; Xu=EX; out=[]
        z=np.zeros((M.n,1)); Xd=Dual(s.X,IA(z,z))
        for j,pv in enumerate(ps):
            p=IA.c(np.array(float(pv)))
            Pb=wmean(M,s.Pi,p); Xb=wmean(M,s.X,p)
            Xc=Xb+M.sg*Pb+p; Pic=M.b*Pb+M.k*Xc; q=M.q
            TP=q*Pic+(1.0-q)*Pu[j]; TX=q*Xc+(1.0-q)*Xu[j]
            PiN=M.interp(s.Pd,s.D1(IA(np.array([float(pv)]),np.array([float(pv)])))).v[0]
            XN=M.interp(Xd,s.D1(IA(np.array([float(pv)]),np.array([float(pv)])))).v[0]
            dP=TP-PiN; dX=TX-XN
            out.append(dict(p=float(pv),kind=info[j],dP=[float(dP.lo),float(dP.hi)],dX=[float(dX.lo),float(dX.hi)]))
        return out
if __name__=='__main__':
    rho=float(sys.argv[1]); f=float(sys.argv[2]); xfile=sys.argv[3]; Np=int(sys.argv[4]); K=int(sys.argv[5]); S=int(sys.argv[6]); sub=int(sys.argv[7])
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(xfile)
    pc=np.linspace(-float(M.Pb.mid),float(M.Pb.mid),Np)
    ps=[pc[c]+(pc[c+1]-pc[c])*k/(sub+1) for c in range(Np-1) for k in range(0,sub+1)]+[pc[-1]]
    ps=[(1e-3 if abs(v)<1e-3 else v) for v in ps]  # p=0 exactly puts the switch point m0 at 0 (symmetric case); sample just beside it
    t=time.time(); out=EncP(M,x).run_at(ps,S)
    am=lambda iv: max(abs(iv[0]),abs(iv[1]))
    node=[o for i,o in enumerate(out) if i%(sub+1)==0]; mid=[o for i,o in enumerate(out) if i%(sub+1)!=0]
    res=dict(rho=rho,f=f,x=xfile,S=S,sub=sub,secs=time.time()-t,
             max_node_dP=max(am(o['dP']) for o in node),max_between_dP=max(am(o['dP']) for o in mid),
             max_node_dX=max(am(o['dX']) for o in node),max_between_dX=max(am(o['dX']) for o in mid),points=out)
    print(json.dumps({k:v for k,v in res.items() if k!='points'}),flush=True)
    json.dump(res,open('r15_between_%s_%s_%s.json'%(rho,f,xfile.replace('.npy','')),'w'),indent=1)
