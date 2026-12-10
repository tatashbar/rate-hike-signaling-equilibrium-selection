"""Condition D3 read off rigorously on the certified box of the ODD fixed point (radius from pcert_{rho}_{f}.json).
Usage: python3 -I oddd3.py rho f"""
import sys,os,json
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.join(HERE,'rho08'))
PROJ=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'..','project'); sys.path.insert(0,PROJ)   # code/project
import numpy as np, brho
from r13_ia import IA
from r13_krawczyk import read_off
cwd=os.getcwd(); os.chdir(PROJ); from r13_post import iii_fine; os.chdir(cwd)
rho=float(sys.argv[1]); f=float(sys.argv[2]); pc=json.load(open(os.path.join(HERE,'rho08','pcert_%s_%.4f.json'%(rho,f))))
x=np.load(os.path.join(HERE,'rho08','x_%s_%.4f.npy'%(rho,f))); M,x,res,_=brho.solve(rho,f,x,it=3); r=pc['r']
x=0.5*(x+brho.R(x)); B=IA(x-r,x+r); ro=read_off(M,B); fine=iii_fine(M,B)
out=dict(rho=rho,f=f,r=r,res=res,odd_cert=pc['odd_krawczyk_ok'],S_over_psi=ro['S_over_psi'],L_over_psi=ro['L_over_psi'],D3iii_fine=fine,
  D3_holds=bool(ro['S_over_psi']<1 and ro['L_over_psi']>-1 and fine>=0))
print(json.dumps(out)); json.dump(out,open(os.path.join(HERE,'rho08','oddd3_%s_%.4f.json'%(rho,f)),'w'),indent=1)
