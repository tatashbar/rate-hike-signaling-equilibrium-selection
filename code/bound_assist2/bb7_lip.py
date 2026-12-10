# bb7: p-Lipschitz constant of the rows of A (linear and stage parts) in the weighted norm, from a float Jacobian.
# Lip_i = sum_j |w_i A_{i+1,j}/w_j - w_i A_{i,j}/w_j| / dp, separately for Pi rows and X rows.
import sys,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project')); sys.path.insert(0,'../bound_assist')
from r13_disc import Disc
from r13_solve import qof
n=int(sys.argv[1]); J=np.load(sys.argv[2]); w=float(sys.argv[3])
q=float(qof(0.5,0.1)); b=0.99; k=0.1; s=1.0
M=Disc(q=qof(0.5,0.1),Np=n,K=4,Na=9); Wb=M.Wbar.mid
L=np.block([[q*(b+k*s)*Wb, q*k*Wb],[q*s*Wb, q*Wb]]); A=J+np.eye(2*n); S=A-L
d=np.r_[np.ones(n),w*np.ones(n)]
dp=2/(n-1)
for name,Mx in [('linear',L),('stage',S),('total',A)]:
    Z=(d[:,None]*Mx)/d[None,:]
    for blk,rs in [('Pi',slice(0,n)),('X',slice(n,2*n))]:
        R=Z[rs]; D=abs(np.diff(R,axis=0)).sum(1)/dp
        i=np.argsort(D)[-4:]
        print('%-6s %-2s Lip max=%.3f median=%.3f  worst cells'%(name,blk,D.max(),np.median(D)),i,np.round(D[i],2))
