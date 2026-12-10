"""Point certificate on the odd branch of M_N (32/40, rho=1/2) at the float solution xodd_{f}.npy: counts frozen at
the centre (the paper's stated definition), the paper's Krawczyk test (r13_krawczyk.krawczyk), a rigorous check
that the frozen counts are the canonical ones on the whole box (asym.counts_on_box), the symmetry facts of EQUIV.md,
oddness of x* by uniqueness, and rigorous bounds on the odd and even blocks of [DT_N] over the box:
rho <= ||[A]^k||^(1/k), and where the even block has a real eigenvalue above 1, a certified real eigenvalue
in (la, lb) by a sign change of det(lambda I - A) (detcert.py).  Usage: python3 -I pcert.py f [kmax]"""
import sys,os,json,time
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OC=os.path.join(HERE,'..','project')
sys.path.insert(0,HERE); sys.path.insert(0,OC)
src=open(os.path.join(OC,'oddcert2.py')).read().split("mode=sys.argv[1]")[0]
exec(compile(src,'oddcert2_helpers','exec'))
sys.path.insert(0,os.path.join(HERE,'rho08'))
from brho import mk,solve,Qo,Qe,R,n,N
from branch import perm
from asym import counts_on_box,frozen_counts
from detcert import real_eig_above
rho=float(sys.argv[1]); f=float(sys.argv[2]); kmax=4096; t=time.time()
x=np.load(os.path.join(HERE,'rho08','x_%s_%.4f.npy'%(rho,f)))
M,x,res,_=solve(rho,f,x,it=4); x=0.5*(x+R(x)); M=mk(rho,f,x)
out=dict(f=f,rho=rho,grid='32/40',frozen_at='centre',float_res=res)
def okraw(M,x,r0):
    """Krawczyk test for the fixed-point problem restricted to odd profiles, x = Q_o y, F_o(y) = L_o F(Q_o y).
    Y = y +- r0; the full box X = x +- r0 is the interval hull of Q_o Y.  K(Y) inside Y gives a unique zero y* of F_o
    in Y; equivariance makes F(Q_o y) odd, and L_o is injective on odd vectors, so x* = Q_o y* is the unique odd
    fixed point of T_N in X."""
    Lo_=0.5*Qo.T; y=Lo_@x; m=len(y)
    F0,J0,_=M.F(IA.c(x),box=True); X=IA(x-r0,x+r0); FX,JX,kinds=M.F(X,box=True)
    LoI=IA(Lo_,Lo_); QoI=IA(Qo,Qo)
    Jo_mid=Lo_@J0.mid@Qo; A=np.linalg.inv(Jo_mid); AI=IA(A,A)
    AF=mm(AI,mm(LoI,IA(F0.lo[:,None],F0.hi[:,None])))
    AJ=mm(AI,mm(mm(LoI,JX),QoI))
    B=IA(_dn(np.eye(m)-AJ.hi),_up(np.eye(m)-AJ.lo)); aB=np.maximum(np.abs(B.lo),np.abs(B.hi))
    lhs=_up(np.maximum(np.abs(AF.lo),np.abs(AF.hi))[:,0]+_up(aB.sum(1)*r0*(1+(m+2)*eps)+1e-300))
    return bool(np.all(lhs<r0)),lhs,kinds,float(aB.sum(1).max())
full=[]
for r0 in (1e-10,1e-9):
    okf,lhsf,*_=krawczyk(M,x,np.full(N,r0)); full.append((r0,bool(okf),float(lhsf.max()/r0)))
out['full_krawczyk']=full
for r0 in (3e-12,6e-12,1e-11,3e-11,1e-10,3e-10,1e-9):
    ok,lhs,kinds,normB=okraw(M,x,r0)
    if ok: break
out['odd_kraw_normB']=normB
X=IA(x-r0,x+r0); odd_dev=float(_up(np.abs(x-R(x)).max()))
ks=''.join(c[0] for c in kinds); mir={'l':'h','h':'l','t':'t','n':'n'}
cnt=frozen_counts(M)
out.update(r=r0,odd_krawczyk_ok=bool(ok),kraw_lhs_max=float(lhs.max()),centre_odd_dev=odd_dev,
  counts_not_canonical=counts_on_box(M,X),kinds=ks,sym_kinds=(ks==''.join(mir[c] for c in ks[::-1])),
  sym_nodes=overlap(IA(M.pc.lo,M.pc.hi),IA(-M.pc.hi[::-1],-M.pc.lo[::-1])),
  sym_Wbar=overlap(M.Wbar,IA(M.Wbar.lo[::-1,::-1],M.Wbar.hi[::-1,::-1])),
  sym_counts=all((n-1-j) in cnt and cnt[n-1-j]==(-c[0],c[1]) for j,c in cnt.items()),n_frozen_counts=len(cnt))
rng=np.random.default_rng(0); impl=[]
for _ in range(3):
    y=x+1e-7*rng.standard_normal(N); Fy,_,_=M.F(IA.c(y)); Fry,_,_=M.F(IA.c(R(y)))
    impl.append(float(np.abs((Fry.mid+R(y))-R(Fy.mid+y)).max()))
out['impl_equiv_test_max']=max(impl)
_,J,_=M.F(X,box=True); DT=IA(_dn(J.lo+np.eye(N)),_up(J.hi+np.eye(N)))
Lo=0.5*Qo.T; Le=0.5*Qe.T     # n even: exact left inverses
Ao=mm(mm(IA(Lo,Lo),DT),IA(Qo,Qo)); Ae=mm(mm(IA(Le,Le),DT),IA(Qe,Qe))
sro=float(np.abs(np.linalg.eigvals(midrad(Ao)[0])).max())
eve=np.linalg.eigvals(midrad(Ae)[0]); lt=eve[np.argmax(np.abs(eve))]
(bo,ko),_=powbound(Ao,kmax); out.update(max_width_DT=float((DT.hi-DT.lo).max()),odd_float=sro,odd_bound=bo,odd_k=ko,
  even_float=[float(lt.real),float(lt.imag)])
if abs(lt)<1:
    (be,ke),nb=powbound(Ae,kmax); out.update(even_bound=be,even_k=ke)
elif abs(lt.imag)<1e-12:
    lo_,hi_=1.0,float(lt.real); best=None; r=real_eig_above(Ae.lo,Ae.hi,1.0,hi_+0.5)
    if r['ok']:
        best=r
        for _ in range(30):
            mid=0.5*(lo_+hi_); r=real_eig_above(Ae.lo,Ae.hi,mid,hi_+0.5)
            if r['ok']: best=r; lo_=mid
            else: hi_=mid
    out.update(even_eig_certified=best is not None,even_eig_lower=best['la'] if best else None,even_detail=best)
out['secs']=time.time()-t
print(json.dumps(out),flush=True); json.dump(out,open(os.path.join(HERE,'rho08','pcert_%s_%.4f.json'%(rho,f)),'w'),indent=1)
