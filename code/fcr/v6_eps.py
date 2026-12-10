"""(H1)/(H2)/(H0) float estimates at w=1/4 with Jacobians at K=160 on 32/64/128/256 nodes.
eps(c->f) = ||(I-P_c) A_f||_w seen on the fine grid; eta(c,f) = ||R_{f->c} A_f P_{c->f} - A_c||_w;
alpha = ||A_c||_w; float K_N = ||(I-A_c)^{-1}||_w; Lip_p(A) from row differences of A_f."""
import sys,os,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
sys.path.insert(0,B+'bound_assist')
from ba1_tail import prol
w=0.25
def sc(M,n):
    d=np.r_[np.ones(n),w*np.ones(n)]; return (d[:,None]*M)/d[None,:]
nrm=lambda M: abs(M).sum(1).max()
J={64:np.load(B+'bound_assist2/J64_160.npy'),128:np.load(B+'bound_assist2/J128_160.npy'),
   256:np.load(sys.argv[1] if len(sys.argv)>1 else 'eps256/J256_160.npy')}
A={n:J[n]+np.eye(2*n) for n in (64,128,256)}
def I2(M): return np.kron(np.eye(2),M)
def eps(nc,nf):
    Q=np.eye(2*nf)-I2(prol(nc,nf))@I2(prol(nf,nc)); return nrm(sc(Q@A[nf],nf))
def eta(nc,nf):
    return nrm(sc(I2(prol(nf,nc))@A[nf]@I2(prol(nc,nf))-A[nc],nc))
def lip(nf):
    Z=sc(A[nf],nf); dp=2/(nf-1); out=[]
    for rs in (slice(0,nf),slice(nf,2*nf)):
        out.append((abs(np.diff(Z[rs],axis=0)).sum(1)/dp).max())
    return out
for nc,nf in [(32,64),(32,128),(32,256),(64,128),(64,256),(128,256)]:
    print('eps %3d -> %3d : %.4f'%(nc,nf,eps(nc,nf)))
for nc,nf in [(64,128),(64,256),(128,256)]:
    print('eta %3d (fine %3d): %.4f'%(nc,nf,eta(nc,nf)))
for n in (64,128,256):
    KN=nrm(np.linalg.inv(sc(np.eye(2*n)-A[n],n))); print('n=%3d alpha=%.4f float K_N=%.3f Lip_p rows (Pi,X)=(%.3f, %.3f)'%((n,nrm(sc(A[n],n)),KN)+tuple(lip(n))))
