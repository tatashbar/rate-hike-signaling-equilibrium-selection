# bound_assist 1: float (non-rigorous) look at the tail of DT between grids.
# Imports the author's code read-only.  E = J64 I - I J32 on 32-nodal inputs.
import sys,time,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project'))
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
def jac(Np,K):
    M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); x=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project','')+'r13_x_%d_%d.npy'%(Np,K))
    t=time.time(); Fv,J,k=M.F(IA.c(x)); print('F',Np,K,'%.0fs'%(time.time()-t),'res %.1e'%abs(Fv.mid).max(),flush=True)
    return M,x,J.mid
def prol(n1,n2):
    g1=np.linspace(-1,1,n1); g2=np.linspace(-1,1,n2); P=np.zeros((n2,n1))
    for i in range(n1):
        e=np.zeros(n1); e[i]=1; P[:,i]=np.interp(g2,g1,e)
    return P
if __name__=='__main__':
    K=int(sys.argv[1]) if len(sys.argv)>1 else 40
    M3,x3,J3=jac(32,K); M6,x6,J6=jac(64,K)
    np.save('J32_%d.npy'%K,J3); np.save('J64_%d.npy'%K,J6)
    P=prol(32,64); I2=np.kron(np.eye(2),P)
    E=J6@I2-I2@J3
    k=0.1
    for name,w3,w6 in [('raw',np.ones(64),np.ones(128)),('scaled X*kappa',np.r_[np.ones(32),k*np.ones(32)],np.r_[np.ones(64),k*np.ones(64)])]:
        Es=(w6[:,None]*E)/w3[None,:]; A3=(w3[:,None]*(J3+np.eye(64)))/w3[None,:]; A6=(w6[:,None]*(J6+np.eye(128)))/w6[None,:]
        inv3=np.linalg.inv(-(w3[:,None]*J3)/w3[None,:])
        print(name,'||E||=%.3e ||A32||=%.3f ||A64||=%.3f ||(I-A32)^-1||=%.2f'%(abs(Es).sum(1).max(),abs(A3).sum(1).max(),abs(A6).sum(1).max(),abs(inv3).sum(1).max()))
        rows=abs(Es).sum(1); print('  worst rows (64 index):',np.argsort(rows)[-6:],rows[np.argsort(rows)[-6:]])
