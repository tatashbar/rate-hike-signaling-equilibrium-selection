"""Self-contained odd/even certificate at a certified fixed point of M_N (round 2).
For one point it
 1. builds T_N exactly as the paper's certificate does: integer step counts frozen at the Newton starting point
    (batch points, r13_batch.init; cert_all.py FREEZE=start) -- node-play points have no frozen counts;
 2. re-runs the paper's Krawczyk test (r13_krawczyk.krawczyk) on the paper's box: x* unique in X = xbar +- r,
    and |x* - xbar| <= lhs;
 3. checks rigorously the discrete symmetry facts the equivariance proof (EQUIV.md) uses:
    (a) nodes symmetric: p_{n-1-j} = -p_j (enclosures overlap);   (b) Wbar[n-1-j,n-1-c] and Wbar[j,c] overlap;
    (c) path kinds mirror (l<->h, t<->t, n<->n);                    (d) frozen counts kappa_j = kappa_{n-1-j}, and the
        frozen side of m0 is mirrored;
    (e) the node-play path grid -2+ih, h=4/(2K+1), is symmetric (exact);
    and, as an implementation test, |T(Rx) - R T(x)| at random non-odd x near xbar (floating point);
 4. oddness: if T_N is equivariant, R x* is a fixed point; |R x* - xbar| <= lhs + |R xbar - xbar| < r puts it in X,
    so R x* = x* by uniqueness;
 5. odd block A_o = L_o [DT] Q_o, even block A_e = L_e [DT] Q_e (exact bases); rigorous bounds
    rho(A) <= ||[A]^k||^(1/k);
 6. where the even block has a real eigenvalue above 1 (floating point), a Krawczyk enclosure of that eigenpair,
    valid for every matrix in [A_e] (Rump's eigenpair method, normalisation v_k = 1).
Usage: python3 -I oddcert2.py batch rho f r      |  python3 -I oddcert2.py node rho f r Np K"""
import sys,os,json,time
PROJ=os.path.dirname(os.path.abspath(__file__))   # this folder (code/project); node points read ../dgt1
OUT=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,PROJ); sys.path.insert(0,PROJ+'/../dgt1')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA,_up,_dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk
eps=np.finfo(float).eps
def midrad(A):
    Am=0.5*A.lo+0.5*A.hi; Ar=_up(np.maximum(A.hi-Am,Am-A.lo)*(1+2*eps)+1e-300); return Am,Ar
def mm(A,B):
    Am,Ar=midrad(A); Bm,Br=midrad(B); k=Am.shape[1]; g=1.0+(k+4)*eps
    C=Am@Bm; aA=np.abs(Am); aB=np.abs(Bm)
    err=_up((aA@Br+Ar@aB+Ar@Br)*g+(k+2)*eps*(aA@aB)*g+1e-300)
    return IA(_dn(C-err),_up(C+err))
def ninf(A): return float(_up(np.maximum(np.abs(A.lo),np.abs(A.hi)).sum(1).max()*(1+A.lo.shape[1]*eps)))
def powbound(A,kmax=512):
    P=A; k=1; best=(ninf(A),1); nb={1:best[0]}
    while k<kmax:
        P=mm(P,P); k*=2; nk=ninf(P); nb[k]=nk
        b=float(np.nextafter(nk**(1.0/k)*(1+8*eps),np.inf))
        if b<best[0]: best=(b,k)
    return best,nb
def overlap(A,B): return bool(np.all((A.lo<=B.hi)&(B.lo<=A.hi)))
def eig_kraw(A,rad=1e-8):
    """A: IA (m,m). Leading real eigenvalue of mid(A) above 1; returns enclosure valid for every matrix in A."""
    Am,_=midrad(A); m=Am.shape[0]
    ev,V=np.linalg.eig(Am); o=np.argsort(-np.abs(ev)); lt=ev[o[0]]
    if abs(lt.imag)>1e-12: return dict(ok=False,why='leading eigenvalue complex')
    lt=float(lt.real); v=V[:,o[0]].real; k=int(np.argmax(np.abs(v))); v=v/v[k]
    idx=[i for i in range(m) if i!=k]
    Jm=np.hstack([(Am-lt*np.eye(m))[:,idx],-v[:,None]]); R=np.linalg.inv(Jm); RI=IA(R,R)
    VI=IA(v[:,None],v[:,None])
    for rad in (1e-8,1e-6,1e-4,1e-3,3e-3,1e-2,2e-2,4e-2,6e-2,8e-2):
        Z=IA(np.full((m,1),-rad),np.full((m,1),rad))      # z=(x_idx, mu)
        G0=mm(A,VI)-IA.c(lt)*VI                           # (A - lt I) v
        mu=Z[m-1:m,:]; x=IA(np.zeros((m,1)),np.zeros((m,1)))
        xl=x.lo.copy(); xh=x.hi.copy(); xl[idx,0]=Z.lo[:m-1,0]; xh[idx,0]=Z.hi[:m-1,0]; X=IA(xl,xh)
        lam=IA.c(lt)+IA(mu.lo[0,0],mu.hi[0,0])
        AmlI=A-IA(np.eye(m),np.eye(m))*lam
        J=IA(np.hstack([AmlI.lo[:,idx],-(VI+X).hi]),np.hstack([AmlI.hi[:,idx],-(VI+X).lo]))
        RJ=mm(RI,J); B=IA(_dn(np.eye(m)-RJ.hi),_up(np.eye(m)-RJ.lo))
        Kc=mm(B,Z)-mm(RI,G0)
        lhs=np.maximum(np.abs(Kc.lo),np.abs(Kc.hi))
        if np.all(lhs<rad):
            mu_hi=float(_up(lhs[m-1,0])); return dict(ok=True,lam_mid=lt,lam_lo=float(_dn(lt-mu_hi)),lam_hi=float(_up(lt+mu_hi)),rad=rad,ratio=float(lhs.max()/rad))
    return dict(ok=False,why='Krawczyk failed up to rad %.0e'%rad,lam_mid=lt,last_ratio=float(lhs.max()/rad))
mode=sys.argv[1]; rho=float(sys.argv[2]); f=float(sys.argv[3]); r0=float(sys.argv[4]); t=time.time()
if mode=='node':
    from node_disc import NodeDisc
    Np,K=int(sys.argv[5]),int(sys.argv[6]); M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=Np,K=K,Na=2*K+1,ga=1)
    x=np.load(PROJ+'/../dgt1/nodeN_x_%g_%g_%d_%d.npy'%(rho,f,Np,K)); M.segs={}; M.F(IA.c(x))   # no 'tz' nodes expected
    frozen_at='centre (node point)'
else:
    Np,K=32,40; rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1)
    x=np.load(PROJ+'/r14_x_%s_%s.npy'%(rho,f))
    cwd=os.getcwd(); os.chdir(PROJ)
    from r13_batch import init as init_batch
    x0=init_batch(rho,f,Np,float(rr/(1-rr))); os.chdir(cwd)
    M.segs={}; M.F(IA.c(x0)); frozen_at='Newton starting point (as cert_all.py)'
n=M.n; N=2*n; perm=np.concatenate([np.arange(n)[::-1],n+np.arange(n)[::-1]])
R=lambda v: -v[perm]
# 2. Krawczyk on the paper's box with this map
ok,lhs,FX,kinds,ksec,res,aB=krawczyk(M,x,np.full(N,r0))
odd_dev=float(_up(np.abs(x-R(x)).max()))
oddness_ok=bool(ok and float(_up(lhs.max()+odd_dev))<r0)
# 3. symmetry facts
pc=M.pc; sym_nodes=overlap(IA(pc.lo,pc.hi),IA(-pc.hi[::-1],-pc.lo[::-1]))
Wb=M.Wbar; Wr=IA(Wb.lo[::-1,::-1],Wb.hi[::-1,::-1]); sym_W=overlap(Wb,Wr)
ks=''.join(c[0] for c in kinds); mir={'l':'h','h':'l','t':'t','n':'n'}; sym_kinds=(ks==''.join(mir[c] for c in ks[::-1]))
cnt={}
for j,v in M.segs.items():
    if isinstance(v[0][0][0],str):
        sgn=-1 if len(v[0])==2 else 1; k1=[sg for sg in v if len(sg)==2][0][0][2]; cnt[j]=(sgn,k1)
sym_counts=all((n-1-j) in cnt and cnt[n-1-j]==(-c[0],c[1]) for j,c in cnt.items())
# implementation test: T(Rx) vs R T(x) at random non-odd points near xbar (floating point)
rng=np.random.default_rng(0); impl=[]
for _ in range(3):
    y=x+1e-7*rng.standard_normal(N)
    Fy,_,_=M.F(IA.c(y)); Fry,_,_=M.F(IA.c(R(y)))
    impl.append(float(np.abs((Fry.mid+R(y))-R(Fy.mid+y)).max()))
# 5. blocks
_,J,_=M.F(IA(x-r0,x+r0),box=True)
DT=IA(_dn(J.lo+np.eye(N)),_up(J.hi+np.eye(N)))
h=n//2; Qo=np.zeros((N,2*h)); Qe=np.zeros((N,2*h+(2 if n%2 else 0))); Le=np.zeros(Qe.shape[::-1])
for b in (0,1):
    for i in range(h):
        Qo[b*n+i,b*h+i]=1; Qo[b*n+n-1-i,b*h+i]=-1
        Qe[b*n+i,b*h+i]=1; Qe[b*n+n-1-i,b*h+i]=1; Le[b*h+i,b*n+i]=0.5; Le[b*h+i,b*n+n-1-i]=0.5
    if n%2: Qe[b*n+h,2*h+b]=1; Le[2*h+b,b*n+h]=1
Lo=0.5*Qo.T
Ao=mm(mm(IA(Lo,Lo),DT),IA(Qo,Qo)); Ae=mm(mm(IA(Le,Le),DT),IA(Qe,Qe))
sro=float(np.abs(np.linalg.eigvals(midrad(Ao)[0])).max()); sre=float(np.abs(np.linalg.eigvals(midrad(Ae)[0])).max())
(bo,ko),_=powbound(Ao); (be,ke),_=powbound(Ae)
eig=eig_kraw(Ae) if sre>1 else None
out=dict(mode=mode,grid='%d/%d'%(M.Np,M.K),rho=rho,f=f,r=r0,frozen_at=frozen_at,kinds=ks,krawczyk_ok=bool(ok),kraw_lhs_max=float(lhs.max()),
  centre_odd_dev=odd_dev,oddness_certified=oddness_ok,sym_nodes=sym_nodes,sym_Wbar=sym_W,sym_kinds=sym_kinds,sym_counts=sym_counts,
  n_frozen_counts=len(cnt),impl_equiv_test_max=max(impl),max_width_DT=float((DT.hi-DT.lo).max()),
  odd_float=sro,odd_bound=bo,odd_k=ko,even_float=sre,even_bound=be,even_k=ke,even_eig=eig,secs=time.time()-t)
print(json.dumps(out),flush=True)
json.dump(out,open(os.path.join(OUT,'oc2_%s_%s_%s_%d_%d.json'%(mode,rho,f,M.Np,M.K)),'w'),indent=1)
