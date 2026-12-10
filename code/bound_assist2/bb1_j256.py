# bound_assist2 / bb1: Newton solve of M_N at 256/40 from the 128/40 center; save the float Jacobian.
# Imports the author's code read-only.
import sys,time,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project')); sys.path.insert(0,'../bound_assist')
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from ba1_tail import prol
x1=np.load('../bound_assist/x_128_40.npy'); x=np.kron(np.eye(2),prol(128,256))@x1
M=Disc(q=qof(0.5,0.1),Np=256,K=40,Na=81)
for i in range(4):
    t=time.time(); Fv,J,kd=M.F(IA.c(x)); r=Fv.mid; print(i,'|F|=%.2e %.0fs'%(abs(r).max(),time.time()-t),flush=True)
    np.save('J256_40.npy',J.mid)
    if abs(r).max()<1e-13: break
    x=x-np.linalg.solve(J.mid,r)
np.save('x_256_40.npy',x); print('kinds',''.join(c[0] for c in kd),flush=True)
