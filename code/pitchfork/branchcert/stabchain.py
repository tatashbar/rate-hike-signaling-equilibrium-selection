"""Stability and Condition D3 on every box of a certified chain (chain_{tag}.jsonl): with q the box's interval Q_i and
x in X_i = xt +- r (which contains the branch point x(q) for every q in Q_i), rho(DT_N) <= ||[DT]^k||^(1/k) over the
interval matrix, and D3 read off rigorously on X_i (D3 does not involve q). Counts re-checked canonical on each box.
Runs with python3 -I from any folder. Usage: python3 -I stabchain.py tag"""
import sys,os,json,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PIT=os.path.dirname(HERE); PRJ=os.path.join(PIT,'..','project')
sys.path.insert(0,os.path.join(PIT,'..','dgt1')); sys.path.insert(0,PRJ); sys.path.insert(0,os.path.join(PIT,'rho08')); sys.path.insert(0,PIT)
exec(compile(open(os.path.join(PRJ,'oddcert2.py')).read().split('mode=sys.argv[1]')[0],'oc2h','exec'))
exec(compile(open(os.path.join(PIT,'rho08','asym_rho.py')).read().split('def cert(')[0].split('from brho import blocks,R,n,N')[1],'cob','exec'))
import brho
from brho import n,N
from r13_disc import I
from r13_krawczyk import read_off
from fractions import Fraction as Fr
cwd=os.getcwd(); os.chdir(PRJ); from r13_post import iii_fine; os.chdir(cwd)
tag=sys.argv[1]; rho=float(sys.argv[2]) if len(sys.argv)>2 else 0.5
boxes=[json.loads(l) for l in open(os.path.join(HERE,'chain_%s.jsonl'%tag))]
M,_,_,_=brho.solve(rho,boxes[0]['f_lo'],np.array(boxes[0]['xt']),it=2)
out=open(os.path.join(HERE,'stab_%s.jsonl'%tag),'w'); t0=time.time(); worst=dict(spec=0,S=0,L=9,iii=9); bad=0
for i,b in enumerate(boxes):
    xt=np.array(b['xt']); r=b['r']; X=IA(xt-r,xt+r)
    cb=counts_on_box(M,X)
    if cb: M,_,_,_=brho.solve(rho,0.5*(b['f_lo']+b['f_hi']),xt,it=2); cb=counts_on_box(M,X)
    a=I(Fr(b['q_lo'])); c=I(Fr(b['q_hi'])); M.q=IA(np.minimum(a.lo,c.lo),np.maximum(a.hi,c.hi))
    _,J,_=M.F(X,box=True); DT=IA(_dn(J.lo+np.eye(N)),_up(J.hi+np.eye(N))); (sb,k),_=powbound(DT,4096)
    ro=read_off(M,X); fine=iii_fine(M,X)
    ok=bool(not cb and sb<1 and ro['S_over_psi']<1 and ro['L_over_psi']>-1 and fine>=0); bad+=not ok
    rec=dict(i=i,f_lo=b['f_lo'],f_hi=b['f_hi'],r=r,counts_bad=cb,spec_bound=sb,k=k,S=ro['S_over_psi'],L=ro['L_over_psi'],iii=fine,ok=ok)
    out.write(json.dumps(rec)+'\n'); out.flush()
    worst=dict(spec=max(worst['spec'],sb),S=max(worst['S'],ro['S_over_psi']),L=min(worst['L'],ro['L_over_psi']),iii=min(worst['iii'],fine))
print('DONE',tag,len(boxes),'bad',bad,json.dumps(worst),'secs',time.time()-t0,flush=True)
