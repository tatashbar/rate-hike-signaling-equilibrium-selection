# bb5: scan the weight w in the norm max(|Pi|, w|X|): K_N (coarse), alpha, eps (fine->coarse), and the Lemma Q margin.
import sys,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project')); sys.path.insert(0,'../bound_assist')
from ba1_tail import prol
nc=int(sys.argv[1]); Jc=np.load(sys.argv[2]); nf=int(sys.argv[3]); Jf=np.load(sys.argv[4])
def sc(M,n,w):
    d=np.r_[np.ones(n),w*np.ones(n)]; return (d[:,None]*M)/d[None,:]
Q=np.eye(2*nf)-np.kron(np.eye(2),prol(nc,nf))@np.kron(np.eye(2),prol(nf,nc))
Af=Jf+np.eye(2*nf)
for w in [0.1,0.15,0.2,0.25,0.3,0.4,0.5]:
    KN=abs(np.linalg.inv(sc(-Jc,nc,w))).sum(1).max(); al=abs(sc(Jc+np.eye(2*nc),nc,w)).sum(1).max()
    eps=abs(sc(Q@Af,nf,w)).sum(1).max(); need=1/(1+KN*al)
    print('w=%.2f K_N=%.2f alpha=%.3f eps=%.4f need<%.4f  theta=%.3f'%(w,KN,al,eps,need,eps*(1+KN*al)))
