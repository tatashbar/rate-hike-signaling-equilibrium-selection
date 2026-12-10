"""Non-odd fixed points of M_N (32/40, rho=1/2) for f past the even crossing: Newton from x_odd + c v_even, counts
frozen at the converged centre (the paper's definition), then the paper's Krawczyk test on x_a and on R x_a, a
rigorous check that the frozen counts are the ceil(K|m0|/2) counts on the whole box (copied from cert_all.py), and
disjointness from the certified odd box.  Usage: python3 -I asym.py f c r"""
import sys,os,json,time
PROJ=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'..','project'); sys.path.insert(0,PROJ)   # code/project
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,HERE)
import numpy as np
from r13_ia import IA,Dual
from r13_krawczyk import krawczyk
from branch import Qe
sys.path.insert(0,os.path.join(HERE,'rho08'))
import brho
from brho import blocks,R,n,N
def frozen_counts(M):
    out={}
    for j,v in M.segs.items():
        if not isinstance(v[0][0][0],str): continue
        sgn=-1 if len(v[0])==2 else +1; k1=[seg for seg in v if len(seg)==2][0][0][2]; out[j]=(sgn,k1)
    return out
def counts_on_box(M,X):
    Pd=M.PiD(X[:n]); sl=M.slopes(Pd); bad=[]
    for j,(sgn,k1) in sorted(frozen_counts(M).items()):
        Kf=IA.c(np.array([float(M.K)]))
        ma=IA.c(np.array([0.0])) if k1==1 else IA.c(np.array([2.0*(k1-1)]))/Kf; mb=IA.c(np.array([2.0*k1]))/Kf
        if sgn>0: lo_m,hi_m=ma,mb
        else: lo_m,hi_m=IA(-mb.hi,-mb.lo),IA(-ma.hi,-ma.lo)
        edge=(k1==M.K)
        ok_lo=True if (edge and sgn<0) else bool(M.WG(Pd,sl,M.pc[j],Dual.const(lo_m,n),sgn)[3].v.hi[0]<0)
        ok_hi=True if (edge and sgn>0) else bool(M.WG(Pd,sl,M.pc[j],Dual.const(hi_m,n),sgn)[3].v.lo[0]>0)
        if not (ok_lo and ok_hi): bad.append(int(j))
    return bad
def cert(M,x):
    for r0 in (3e-12,1e-11,3e-11,1e-10,3e-10,1e-9):
        try: ok,lhs,FX,kinds,_,res,_=krawczyk(M,x,np.full(N,r0))
        except Exception as e: ok=False; kinds=[]; err=str(e); continue
        if ok: return dict(ok=True,r=r0,lhs=float(lhs.max()),kinds=''.join(c[0] for c in kinds),counts_not_canonical=counts_on_box(M,IA(x-r0,x+r0)))
    return dict(ok=False)
def solve(f,x,freeze_at=None,it=12): return brho.solve(RHO,f,x,it=it)
if __name__=='__main__':
    RHO=float(sys.argv[1]); f=float(sys.argv[2]); c=float(sys.argv[3]); t=time.time()
    xo=np.load(os.path.join(HERE,'rho08','x_%s_%.4f.npy'%(RHO,f)))
    M,xo,_,Jm=solve(f,xo,freeze_at=xo); DT=Jm+np.eye(N); Ae=0.5*Qe.T@DT@Qe
    ev,V=np.linalg.eig(Ae); w=V[:,np.argmax(np.abs(ev))].real; v=Qe@w; v/=np.abs(v).max()
    x=xo+c*v
    for rep in range(4):
        M,x,res,Jm=solve(f,x,freeze_at=x,it=25)
    ca=cert(M,x)
    xr=R(x); Mr,xr,resr,_=solve(f,xr,freeze_at=xr,it=5); cr=cert(Mr,xr)
    Mo,_,_,_=solve(f,xo,freeze_at=xo,it=1); co=cert(Mo,xo)
    dist=float(np.abs(x-xo).max()); asym=float(np.abs(x-R(x)).max())
    ro,le=blocks(Jm); DTa=Jm+np.eye(N); rad_a=float(np.abs(np.linalg.eigvals(DTa)).max())
    rec=dict(rho=RHO,f=f,c=c,res=res,Pi0=float(0.5*(x[15]+x[16])),X0=float(0.5*(x[n+15]+x[n+16])),Pi_range=[float(x[:n].min()),float(x[:n].max())],
             dist_to_odd=dist,asymmetry=asym,specrad_DT_at_xa=rad_a,cert_xa=ca,cert_Rxa=cr,cert_odd=co,
             separated=bool(ca.get('ok') and co.get('ok') and dist>ca['r']+co['r'] and asym>2*ca['r']),secs=time.time()-t)
    print(json.dumps(rec),flush=True); np.save(os.path.join(HERE,'rho08','xasym_%s_%.4f.npy'%(RHO,f)),x)
    json.dump(rec,open(os.path.join(HERE,'rho08','asym_%s_%.4f.json'%(RHO,f)),'w'),indent=1)
