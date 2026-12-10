"""Certified continuation in f (through q) of the non-odd fixed point of M_N (32/40, s=1/2, a=1) at fixed rho.
Chain of parameter intervals Q_i = hull(q(f_i), q(f_{i+1})), q(f) = qof(rho,f) the exact rationals the model uses.
On each, the parametric Krawczyk test with q an interval: |A F(xt,Q)| + |I - A J(X,Q)| r < r with X = xt +- r gives,
for every q in Q_i, a unique zero x(q) of the frozen map in X_i, depending continuously on q; the frozen counts are
checked canonical on all of X_i (so x(q) is a fixed point of M_N). Gluing: the point Krawczyk image at the right end,
Kend_i = xt - A F(xt,q_{i+1}) + |I - A J(X_i,Q_i)| r (which contains x(q_{i+1})), is checked inside X_{i+1}.
Runs with python3 -I from any folder. Usage: python3 -I pbranch.py rho f_start f_end tag"""
import sys,os,json,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PIT=os.path.dirname(HERE); PRJ=os.path.join(PIT,'..','project')
sys.path.insert(0,os.path.join(PIT,'..','dgt1')); sys.path.insert(0,PRJ); sys.path.insert(0,os.path.join(PIT,'rho08')); sys.path.insert(0,PIT)
import brho
from r13_ia import IA
from r13_disc import I
from r13_solve import qof
from r13_krawczyk import mr_mat
from r13_ia import _up,_dn
exec(compile(open(os.path.join(PIT,'rho08','asym_rho.py')).read().split('def cert(')[0].split('from brho import blocks,R,n,N')[1],'cob','exec'))
from brho import n,N
rho,fa,fb,tag=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
P=PIT+os.sep
x0=np.load(P+'xasym_0.6500.npy') if rho==0.5 else np.load(P+'rho08/xasym_%s_0.9500.npy'%rho)
def Qint(f1,f2):
    a=I(qof(rho,f1)); b=I(qof(rho,f2)); return IA(np.minimum(a.lo,b.lo),np.maximum(a.hi,b.hi))
def newton(M,x,qI,it=8):
    M.q=qI
    for _ in range(it):
        Fv,J,_=M.F(IA.c(x)); r=Fv.mid
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    return x,float(abs(r).max())
M,x,res,_=brho.solve(rho,fa,x0,it=25); print('start res',res,flush=True)
recs=[]; pred=None; f=fa; h=4e-5; Kend=None; t0=time.time(); rebuilds=0
out=open(os.path.join(HERE,'chain_%s.jsonl'%tag),'w')
while f<fb-1e-15:
    f2=min(fb,f+h); fm=0.5*(f+f2); t=time.time()
    try:
        qm=I(qof(rho,fm)); Q=Qint(f,f2)
        if pred is not None: xt=x-pred[0]+(qm.mid[0] if np.ndim(qm.mid) else qm.mid)*0+(float(qof(rho,fm))-pred[1])*pred[2]
        else: xt=x
        M.q=I(1); F1,J1,_=M.F(IA.c(xt),box=True); M.q=I(0); Fz,Jz,_=M.F(IA.c(xt),box=True); M.q=Q
        F0=qm*F1+(1.0-qm)*Fz                                             # F is affine in q (r13_disc line 257)
        qf=float(qof(rho,fm)); A=np.linalg.inv(qf*J1.mid+(1-qf)*Jz.mid)
        Ag=mr_mat(A,F1-Fz)
        AFQ=AF_=mr_mat(A,F0); AFQ=AF_+(Q-qm)*Ag                            # encloses A F(xt,q) for all q in Q (interval ops)
        AF=AF_; Y=np.maximum(abs(AFQ.lo),abs(AFQ.hi))
        need=Y.max()*1.5
        if Kend is not None: need=max(need,1.02*max((Kend.hi-xt).max(),(xt-Kend.lo).max()))
        need=max(need,1.3*Y.max())
        r=need; X=IA(xt-r,xt+r); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX)
        B=np.maximum(np.abs(np.eye(N)-AJ.lo),np.abs(np.eye(N)-AJ.hi)); Br=_up(B@np.full(N,r)*(1+(N+2)*2.3e-16))
        lhs=_up(Y+Br); ok=bool(np.all(lhs<r))
        glue=True if Kend is None else bool(np.all(Kend.lo>=X.lo) and np.all(Kend.hi<=X.hi))
        bad=counts_on_box(M,X) if ok else ['skip']
        if ok and glue and not bad:
            AFe=AF+(I(qof(rho,f2))-qm)*Ag
            Kend=IA(_dn(xt-AFe.hi-Br),_up(xt-AFe.lo+Br))
            rec=dict(f_lo=f,f_hi=f2,q_lo=str(qof(rho,f)),q_hi=str(qof(rho,f2)),r=r,lhs_max=float(lhs.max()),Z=float(B.sum(1).max()),
                     Pi0=float(0.5*(xt[n//2-1]+xt[n//2])),secs=time.time()-t)
            out.write(json.dumps(dict(rec,xt=xt.tolist(),Kend_lo=Kend.lo.tolist(),Kend_hi=Kend.hi.tolist()))+'\n'); out.flush()
            print(json.dumps(rec),flush=True)
            pred=(AF.mid,qf,-Ag.mid); f=f2; x=xt; h=min(h*1.12,3e-4)
        else:
            print('fail f %.6f h %.2e ok %s glue %s bad %s Z %.3f'%(f,h,ok,glue,bad,B.sum(1).max()),flush=True)
            if ok and glue and bad: M,_,_,_=brho.solve(rho,fm,xt,it=3); rebuilds+=1; pred=None; x=xt
            else: h*=0.7
            if h<1e-7: print('STOP: step too small'); break
    except (AttributeError,ValueError,IndexError,TypeError) as e:
        print('exc',f,h,repr(e)[:120],flush=True); h*=0.5
        if h<1e-7: break
print('DONE',tag,f,'boxes',sum(1 for _ in open(os.path.join(HERE,'chain_%s.jsonl'%tag))),'rebuilds',rebuilds,'secs',time.time()-t0,flush=True)
