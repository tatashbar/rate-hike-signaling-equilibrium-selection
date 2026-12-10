# bound_assist 3: Newton solve of M_N at 128/40 from the 64/40 center, save the float Jacobian.
import sys,time,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project'))
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from ba1_tail import prol
x6=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project','')+'r13_x_64_40.npy'); x=np.kron(np.eye(2),prol(64,128))@x6
M=Disc(q=qof(0.5,0.1),Np=128,K=40,Na=81)
for i in range(5):
    t=time.time(); Fv,J,kd=M.F(IA.c(x)); r=Fv.mid; print(i,'|F|=%.2e %.0fs'%(abs(r).max(),time.time()-t),flush=True)
    if abs(r).max()<1e-14: break
    x=x-np.linalg.solve(J.mid,r)
np.save('x_128_40.npy',x); np.save('J128_40.npy',J.mid); print('kinds',''.join(c[0] for c in kd))
