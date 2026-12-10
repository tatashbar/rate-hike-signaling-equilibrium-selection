"""Economics of the odd branch and the non-odd mirror pair of M_N (32/40, rho=1/2, a=1): Condition D3 read off
rigorously on each certified box (r13_krawczyk.read_off, plus D3(iii) on cells split in 32 as r13_post.iii_fine),
and floating-point summaries: Pi, X at the neutral prior, means and spreads under the stationary law of the prior
p' = rho (p + e), e ~ U[-1,1].  Usage: python3 -I econ.py f [f ...]"""
import sys,os,json
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,HERE)
PROJ=os.path.join(HERE,'..','project'); sys.path.insert(0,PROJ)
import numpy as np
from r13_ia import IA
from r13_krawczyk import read_off
from branch import mk,solve,R,n
OC=PROJ; exec(compile(open(os.path.join(OC,'oddcert2.py')).read().split('mode=sys.argv[1]')[0],'oc2h','exec'))
cwd=os.getcwd(); os.chdir(PROJ); from r13_post import iii_fine; os.chdir(cwd)
rng=np.random.default_rng(1); T=200000; e=rng.uniform(-1,1,(T,60)); p=np.zeros(T)
for k in range(60): p=0.5*(p+e[:,k])          # stationary law of the prior, rho=1/2 (support (-1,1))
def summ(M,x,r0,lab):
    Bx=IA(x-r0,x+r0); ro=read_off(M,Bx); fine=iii_fine(M,Bx)
    _,J,_=M.F(Bx,box=True); N2=2*n; DT=IA(_dn(J.lo+np.eye(N2)),_up(J.hi+np.eye(N2)))
    (bnd,kk),_=powbound(DT,4096); sr=float(np.abs(np.linalg.eigvals(midrad(DT)[0])).max())
    g=np.linspace(-1,1,n); Pi=np.interp(p,g,x[:n]); X=np.interp(p,g,x[n:])
    i0=0.5*(x[15]+x[16]); X0=0.5*(x[n+15]+x[n+16])
    D3=bool(ro['S_over_psi']<1 and ro['L_over_psi']>-1 and ro['D3iii_margin']>=0)
    return dict(branch=lab,r=r0,specrad_DT_float=sr,specrad_DT_bound=bnd if sr<1 else None,D3_i_sup_slope_over_psi=ro['S_over_psi'],D3_ii_inf_slope_over_psi=ro['L_over_psi'],D3iii_cells=ro['D3iii_margin'],
      D3iii_fine=fine,z_min=ro['z_min'],D3_holds_cells=D3,D3_holds_fine=bool(ro['S_over_psi']<1 and ro['L_over_psi']>-1 and fine>=0),
      Pi_at_0=i0,X_at_0=X0,mean_Pi=float(Pi.mean()),mean_X=float(X.mean()),sd_Pi=float(Pi.std()),sd_X=float(X.std()),
      mean_Pi2_plus_X2=float((Pi**2+X**2).mean()),P_Pi_pos=float((Pi>0).mean()),slope_lo=ro['slope_lo'],slope_hi=ro['slope_hi'])
out=[]
for f in [float(a) for a in sys.argv[1:]]:
    po=json.load(open(os.path.join(HERE,'pcert_%.4f.json'%f))) if os.path.exists(os.path.join(HERE,'pcert_%.4f.json'%f)) else None
    xo=np.load(os.path.join(HERE,'xodd_%.4f.npy'%f)); M,xo,_,_=solve(f,xo,freeze_at=xo,it=3); xo=0.5*(xo+R(xo)); M=mk(f,xo)
    rec=dict(f=f,odd=summ(M,xo,po['r'] if po else 3e-12,'odd'))
    aj=json.load(open(os.path.join(HERE,'asym_%.4f.json'%f))); xa=np.load(os.path.join(HERE,'xasym_%.4f.npy'%f))
    if aj['Pi0']<0: xa=R(xa)                       # report the member with Pi(0) > 0; the other is its mirror
    Ma,xa,_,_=solve(f,xa,freeze_at=xa,it=3); rec['nonodd']=summ(Ma,xa,max(aj['cert_xa'].get('r',1e-10),aj['cert_Rxa'].get('r',1e-10)),'nonodd (Pi(0)>0)')
    rec['nonodd_certified']=bool(aj['cert_xa'].get('ok') and aj['cert_Rxa'].get('ok'))
    print(json.dumps(rec),flush=True); out.append(rec)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'econ_%s.json'%'_'.join(sys.argv[1:])),'w'),indent=1)
