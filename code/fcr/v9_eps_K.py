"""(H1) estimate eps(c->f)=||(I-P_c)A_f||_w against the signal grid K, on fine prior grids f=128 and 256.
Jacobians: K=40 (bound_assist), K=160 (bound_assist2, eps256), K=320 and 640 (epsK/jK.py). Same norms as v6_eps.py."""
import sys,os,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
H=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,B+'bound_assist')
from ba1_tail import prol
w=0.25
def sc(M,n):
    d=np.r_[np.ones(n),w*np.ones(n)]; return (d[:,None]*M)/d[None,:]
nrm=lambda M: abs(M).sum(1).max(); I2=lambda M: np.kron(np.eye(2),M)
F={(128,40):B+'bound_assist/J128_40.npy',(128,160):B+'bound_assist2/J128_160.npy',(256,160):H+'/eps256/J256_160.npy'}
for n in (128,256):
    for K in (320,640):
        f=H+'/epsK/J%d_%d.npy'%(n,K)
        if os.path.exists(f): F[(n,K)]=f
def lip(A,n):
    Z=sc(A,n); dp=2/(n-1); return tuple((abs(np.diff(Z[rs],axis=0)).sum(1)/dp).max() for rs in (slice(0,n),slice(n,2*n)))
for (n,K),f in sorted(F.items()):
    A=np.load(f)+np.eye(2*n); out=[]
    for nc in (32,64,128):
        if nc<n:
            Q=np.eye(2*n)-I2(prol(nc,n))@I2(prol(n,nc)); out.append('eps %d->%d %.4f'%(nc,n,nrm(sc(Q@A,n))))
    KN=nrm(np.linalg.inv(sc(np.eye(2*n)-A,n)))
    print('Np=%3d K=%3d: '%(n,K)+'; '.join(out)+'; alpha %.4f; float K_N %.3f; Lip_p rows (%.3f, %.3f)'%((nrm(sc(A,n)),KN)+lip(A,n)))
