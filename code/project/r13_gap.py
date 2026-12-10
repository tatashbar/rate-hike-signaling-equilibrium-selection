# Round 13: discretization-gap evidence at rho=0.5, f=0.1. Transfer each coarse solution to a finer model,
# measure the defect there, and compare ||(I-DT_fine)^{-1}|| * defect (Kantorovich prediction) with the actual distance.
import sys,json; sys.path.insert(0,'.')
import numpy as np
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
q=qof(0.5,0.1); out=[]
fine=(64,160); Mf=Disc(q=q,Np=fine[0],K=fine[1],Na=2*fine[1]+1)
xf=np.load('r13_x_64_80.npy'); gf=np.linspace(-1,1,64)
for i in range(10):
    Fv,J,k=Mf.F(IA.c(xf)); r=Fv.mid
    if abs(r).max()<1e-14: break
    xf=xf-np.linalg.solve(J.mid,r)
np.save('r13_x_64_160.npy',xf); inv=np.linalg.inv(-J.mid); invn=float(np.abs(inv).sum(1).max())
for Np,K in ((32,40),(32,80),(48,60),(64,40),(64,80)):
    x=np.load('r13_x_%d_%d.npy'%(Np,K)); g=np.linspace(-1,1,Np)
    xt=np.concatenate([np.interp(gf,g,x[:Np]),np.interp(gf,g,x[Np:])])
    d=float(abs(Mf.F(IA.c(xt))[0].mid).max()); dist=float(abs(xt-xf).max())
    o=dict(Np=Np,K=K,defect=d,predicted=invn*d,actual=dist); out.append(o); print(o,flush=True)
json.dump(dict(fine=fine,inv_norm=invn,Pi1_fine=float(np.interp(1,gf,xf[:64])),X1_fine=float(np.interp(1,gf,xf[64:])),rows=out),open('r13_gap_results.json','w'),indent=1)
print('inv_norm',invn,'Pi1',np.interp(1,gf,xf[:64]),'X1',np.interp(1,gf,xf[64:]))
