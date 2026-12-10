"""Rigorous stability bound rho(DT_N) <= ||[DT]^k||^(1/k) and Condition D3 read-off on the certified box of a
non-odd fixed point xasym_{rho}_{f}.npy.  Usage: python3 -I pairstab.py rho f r"""
import sys,os,json
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'rho08'))
PROJ=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'..','project'); sys.path.insert(0,PROJ)   # code/project
OC=os.path.join(HERE,'..','project'); exec(compile(open(os.path.join(OC,'oddcert2.py')).read().split('mode=sys.argv[1]')[0],'oc2h','exec'))
import brho
from r13_krawczyk import read_off
cwd=os.getcwd(); os.chdir(PROJ); from r13_post import iii_fine; os.chdir(cwd)
rho=float(sys.argv[1]); f=float(sys.argv[2]); r0=float(sys.argv[3])
x=np.load(os.path.join(HERE,'rho08','xasym_%s_%.4f.npy'%(rho,f))); M,x,res,_=brho.solve(rho,f,x,it=3)
B=IA(x-r0,x+r0); _,J,_=M.F(B,box=True); N=len(x); DT=IA(_dn(J.lo+np.eye(N)),_up(J.hi+np.eye(N)))
(b,k),_=powbound(DT,4096); ro=read_off(M,B); fine=iii_fine(M,B); n=N//2
out=dict(rho=rho,f=f,r=r0,res=res,specrad_bound=b,k=k,S_over_psi=ro['S_over_psi'],L_over_psi=ro['L_over_psi'],D3iii_cells=ro['D3iii_margin'],D3iii_fine=fine,
  D3_holds=bool(ro['S_over_psi']<1 and ro['L_over_psi']>-1 and fine>=0),Pi0=float(0.5*(x[n//2-1]+x[n//2])))
print(json.dumps(out)); json.dump(out,open(os.path.join(HERE,'rho08','pairstab_%s_%.4f.json'%(rho,f)),'w'),indent=1)
