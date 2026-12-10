"""Where (I-P_64)A_f is largest on the fine grid f=128, 256 (row, component, prior), and how much comes from the
rows next to the stage-kind switches. Same data and norms as v6_eps.py."""
import sys,os,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
sys.path.insert(0,B+'bound_assist')
from ba1_tail import prol
w=0.25
def sc(M,n):
    d=np.r_[np.ones(n),w*np.ones(n)]; return (d[:,None]*M)/d[None,:]
J={128:np.load(B+'bound_assist2/J128_160.npy'),256:np.load(sys.argv[1] if len(sys.argv)>1 else 'eps256/J256_160.npy')}
I2=lambda M: np.kron(np.eye(2),M)
for nf in (128,256):
    A=J[nf]+np.eye(2*nf); Q=np.eye(2*nf)-I2(prol(64,nf))@I2(prol(nf,64)); R=abs(sc(Q@A,nf)).sum(1)
    p=np.linspace(-1,1,nf)
    for c,nm in ((0,'Pi'),(1,'X')):
        r=R[c*nf:(c+1)*nf]; i=np.argsort(r)[::-1][:5]
        print('fine %d %s: max row sum %.4f; top rows at p='%(nf,nm,r.max())+', '.join('%.3f(%.4f)'%(p[j],r[j]) for j in i)+'; median %.4f'%np.median(r))
