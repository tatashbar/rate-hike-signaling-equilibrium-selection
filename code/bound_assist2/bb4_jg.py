# bb4: like bb3 but with graded anchored first segments (Disc ga parameter, read-only use). Usage: Np K ga start.npy startNp
import sys,time,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project')); sys.path.insert(0,'../bound_assist')
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from ba1_tail import prol
Np=int(sys.argv[1]); K=int(sys.argv[2]); ga=int(sys.argv[3]); x0=np.load(sys.argv[4]); n0=int(sys.argv[5])
x=np.kron(np.eye(2),prol(n0,Np))@x0
M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1,ga=ga)
for i in range(4):
    t=time.time(); Fv,J,kd=M.F(IA.c(x)); r=Fv.mid; print(i,'|F|=%.2e %.0fs'%(abs(r).max(),time.time()-t),flush=True)
    if abs(r).max()<1e-13: break
    x=x-np.linalg.solve(J.mid,r)
np.save('x_%d_%d_g%d.npy'%(Np,K,ga),x); np.save('J%d_%d_g%d.npy'%(Np,K,ga),J.mid); print('kinds',''.join(c[0] for c in kd),flush=True)
