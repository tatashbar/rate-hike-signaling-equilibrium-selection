"""Float Newton solve of M'_N (mn13.py) from the grid solution of nlmpbe.py.  python3 -I solve.py J K [a_num a_den] [kappa sigma] [s_n2]"""
import sys, json, time, numpy as np
import os; HERE=os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode=True; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from ia import IA
from mn13 import Model, envpar, envtag
J=int(sys.argv[1]); K=int(sys.argv[2]); a=Fr(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else Fr(10,9)
init=sys.argv[5] if len(sys.argv)>5 else os.path.join(HERE,'..','out','nl_1_2_0.8_0.1_1_1.111_0.265.json')
M=Model(a=a,J=J,K=K,**envpar())
g=json.load(open(init)); ps=np.array(g['ps']); pj=np.array([float(M.dp_f*j) for j in range(1,J+1)])
x=np.concatenate([np.interp(pj,ps,g['Pi']),np.interp(pj,ps,g['X'])])
for it in range(12):
    t=time.time(); Fv,Jm,info=M.F(IA.c(x),xmid=x); r=Fv.mid
    print('newton',it,'|F| %.3e'%np.abs(r).max(),'%.1fs'%(time.time()-t),''.join(i['kind'][0] for i in info),flush=True)
    if np.abs(r).max()<1e-15: break
    x=x-np.linalg.solve(Jm.mid,r)
tag='J%d_K%d_a%d_%d'%(J,K,a.numerator,a.denominator)+envtag()
np.save(os.path.join(HERE,'x_%s.npy')%tag,x); print('saved x_%s.npy'%tag)
print('Pi(p)/p:',np.round(x[:J]/pj,6))
