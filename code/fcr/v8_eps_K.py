"""(H1) estimate against the signal grid K: eps(c->f)=||(I-P_c)A_f||_w at K=40 and K=160 (same norms as v6_eps.py)."""
import sys,os,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
sys.path.insert(0,B+'bound_assist')
from ba1_tail import prol
w=0.25
def sc(M,n):
    d=np.r_[np.ones(n),w*np.ones(n)]; return (d[:,None]*M)/d[None,:]
nrm=lambda M: abs(M).sum(1).max(); I2=lambda M: np.kron(np.eye(2),M)
F={(40,64):'bound_assist/J64_40.npy',(40,128):'bound_assist/J128_40.npy',(160,64):'bound_assist2/J64_160.npy',(160,128):'bound_assist2/J128_160.npy'}
A={k:np.load(B+f)+np.eye(2*k[1]) for k,f in F.items()}
for K in (40,160):
    for nc,nf in ((32,64),(32,128),(64,128)):
        Q=np.eye(2*nf)-I2(prol(nc,nf))@I2(prol(nf,nc)); print('K=%3d eps %d -> %d : %.4f'%(K,nc,nf,nrm(sc(Q@A[(K,nf)],nf))))
