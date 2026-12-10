# A = (mid DT~(x0) - I)^-1 at the M_N point (var_enc point Jacobian, S = 2000), for kc2_newton / kc2_kraw.
import sys,os,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r13_solve import qof
from node_disc import NodeDisc
from var_enc import VarEnc
F=float(os.environ.get('F','1.08')); RHO=float(os.environ.get('RHO','0.5')); M=NodeDisc(rho=Fr(RHO).limit_denominator(100),q=qof(RHO,F),Np=31,K=321,Na=643); x=np.load(os.environ.get('X0','nodeN_x_%g_%g_31_321.npy'%(RHO,F)))
DT0,_=VarEnc(M,x,0.0).run_jac(2000,verbose=False); A=np.linalg.inv(0.5*(DT0.lo+DT0.hi)-np.eye(62)); np.save('kc2_A_%g_%g.npy'%(RHO,F),A); print('normA',np.abs(A).sum(1).max())
