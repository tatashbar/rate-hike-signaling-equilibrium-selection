# bb2: split eps = ||(I-P_c) A_f|| into the linear (window-average) part and the stage (Pi_u, X_u) part.
import sys,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','project')); sys.path.insert(0,'../bound_assist')
from r13_disc import Disc
from r13_solve import qof
from ba1_tail import prol
k=0.1
def sc(M,nf,nc):
    wf=np.r_[np.ones(nf),k*np.ones(nf)]; wc=np.r_[np.ones(nc),k*np.ones(nc)]
    return (wf[:,None]*M)/wc[None,:]
def rows(M): return abs(M).sum(1)
nf=int(sys.argv[1]); nc=int(sys.argv[2]); Jf=np.load(sys.argv[3])
q=float(qof(0.5,0.1)); b=0.99; s=1.0
M=Disc(q=qof(0.5,0.1),Np=nf,K=4,Na=9); Wb=M.Wbar.mid
L=np.block([[q*(b+k*s)*Wb, q*k*Wb],[q*s*Wb, q*Wb]])
Af=Jf+np.eye(2*nf); S=Af-L
Q=np.eye(2*nf)-np.kron(np.eye(2),prol(nc,nf))@np.kron(np.eye(2),prol(nf,nc))
for name,Mx in [('total',Af),('linear',L),('stage',S)]:
    r=rows(sc(Q@Mx,nf,nf)); i=np.argsort(r)[-5:]
    print('%-7s eps=%.4f  worst rows'%(name,r.max()),i,np.round(r[i],4))
# stage part: Pi rows vs X rows, and how much comes from columns Pi vs X
Sq=sc(Q@S,nf,nf)
print('stage Pi-rows from Pi-cols %.4f, X-cols %.4f'%(rows(Sq[:nf,:nf]).max(),rows(Sq[:nf,nf:]).max()))
print('stage X-rows from Pi-cols %.4f, X-cols %.4f'%(rows(Sq[nf:,:nf]).max(),rows(Sq[nf:,nf:]).max()))
np.save('stage_%d.npy'%nf,S)
