# Float Jacobian of M_N at 256/160, evaluated once at the 128/160 fixed point prolonged to 256 nodes
# (the run printed a residual of 5e-8 at 256/160; enough for an epsilon estimate). Reads project code read-only.
import sys,os,time,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
sys.path.insert(0,B+'project'); sys.path.insert(0,B+'bound_assist')
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from ba1_tail import prol
Np=int(sys.argv[1]); K=160
x0=np.load(B+'bound_assist2/x_128_160.npy')
x=np.kron(np.eye(2),prol(128,Np))@x0
M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1)
t=time.time(); Fv,J,kd=M.F(IA.c(x)); r=Fv.mid
print('Np',Np,'|F|=%.2e %.0fs'%(abs(r).max(),time.time()-t),flush=True)
np.save('J%d_%d.npy'%(Np,K),J.mid); np.save('F%d_%d.npy'%(Np,K),r)
print('kinds',''.join(c[0] for c in kd),flush=True)
