# bound_assist 2: float estimate of eps_N = ||(I - P_N) A|| using a finer grid's Jacobian as A.
# Norm: max(|Pi|, kappa|X|).  Also K_N and ||A_N|| on the coarse grid.
import sys,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project'))
from ba1_tail import prol
k=0.1
def sc(M,nf,nc):  # scale a (2nf x 2nc) matrix to the weighted norm
    wf=np.r_[np.ones(nf),k*np.ones(nf)]; wc=np.r_[np.ones(nc),k*np.ones(nc)]
    return (wf[:,None]*M)/wc[None,:]
def nrm(M): return abs(M).sum(1).max()
def eps(Jf,nf,nc):
    Af=Jf+np.eye(2*nf)
    Pfc=np.kron(np.eye(2),prol(nc,nf)); Rcf=np.kron(np.eye(2),prol(nf,nc))   # prolong coarse->fine, sample fine->coarse
    Q=np.eye(2*nf)-Pfc@Rcf            # I - P_coarse, seen on the fine grid
    return nrm(sc(Q@Af,nf,nf))
if __name__=='__main__':
    K=40
    J32=np.load('J32_%d.npy'%K); J64=np.load('J64_%d.npy'%K)
    A32=J32+np.eye(64); KN=nrm(np.linalg.inv(sc(-J32,32,32))); nA=nrm(sc(A32,32,32))
    e32=eps(J64,64,32)
    print('K_32=%.2f ||A_32||=%.3f eps_32~%.4f  cond=eps(K||A||+1)=%.3f  bound=%.1f'%(KN,nA,e32,e32*(KN*nA+1),(KN*(1+2*nA)+2)/(1-e32*(KN*nA+1))))
    if len(sys.argv)>1:
        J128=np.load(sys.argv[1]); e64=eps(J128,128,64); e32b=eps(J128,128,32)
        A64=J64+np.eye(128); KN6=nrm(np.linalg.inv(sc(-J64,64,64))); nA6=nrm(sc(A64,64,64))
        print('eps_32 (seen on 128)=%.4f  eps_64~%.4f  K_64=%.2f ||A_64||=%.3f cond=%.3f bound=%.1f'%(e32b,e64,KN6,nA6,e64*(KN6*nA6+1),(KN6*(1+2*nA6)+2)/(1-e64*(KN6*nA6+1))))
