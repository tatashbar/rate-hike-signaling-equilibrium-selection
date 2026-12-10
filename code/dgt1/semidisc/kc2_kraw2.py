# Krawczyk/Brouwer test for a fixed point of the semi-discrete map T~ on the ball B = xc + [-r, r]^{2n}
# (same argument as kraw_cont.py; the ball Jacobian now comes from slab_enc.SlabEnc(cell=None), which intersects
#  every box value of D and Delta with its exact affine form in Pi, and brackets the node m0 by its exact affine form):
#   G(y) = y - A (T~(y) - y);  for y in B:  G(y) - xc  in  -A d + |A| 2t [-1,1] + (I - A (DT_main(B) - I)) [-r, r],
#   d = rigorous enclosure of T~(xc) - xc (par_enc, = node_enc), t = bound on the moving-end pieces over B.
#   If that set lies in (-r, r)^{2n}: Brouwer gives y* in B with G(y*) = y*; kappa < 1 makes A invertible, so T~(y*) = y*.
# Also checks D > 1 at the node for every y in B (D is evaluated at points of the node bracket with its affine form,
# plus the m-Lipschitz bound UpsA/(psis (2-|m|)) between points).
# Usage: python3 kc2_kraw.py xcfile djson Sjac r1 [r2 ...]
import sys,json,time,numpy as np
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__))   # code/dgt1/semidisc; imports from here, ../ (code/dgt1) and ../../project
sys.path[:0]=[HERE,_os.path.join(HERE,'..'),_os.path.join(HERE,'..','..','project')]
def _in(fn):
    """Input file: looked up in this folder, then in code/dgt1, then as given."""
    for d in (HERE,_os.path.join(HERE,'..')):
        if _os.path.exists(_os.path.join(d,fn)): return _os.path.join(d,fn)
    return fn
def _out(fn): return _os.path.join(HERE,fn)   # outputs go to this folder
from fractions import Fraction as Fr
from r13_ia import IA,_up,_dn
from r13_solve import qof
from node_disc import NodeDisc
from slab_enc import SlabEnc
import os; F=float(os.environ.get('F','1.08')); RHO=float(os.environ.get('RHO','0.5'))
M=NodeDisc(rho=Fr(RHO).limit_denominator(100),q=qof(RHO,F),Np=31,K=321,Na=643); n=31; I=np.eye(2*n); jn=15
xc=np.load(_in(sys.argv[1])); dj=json.load(open(_in(sys.argv[2]))); Sj=int(sys.argv[3]); rs=[float(v) for v in sys.argv[4:]]
A=np.load(_in('kc2_A_%g_%g.npy'%(RHO,F))); absA=np.abs(A)
d=IA(np.array(dj['dP_lo']+dj['dX_lo']),np.array(dj['dP_hi']+dj['dX_hi']))
Ad=(IA(A,A)*IA(d.lo[None,:],d.hi[None,:])).sum(1); Adm=np.maximum(np.abs(Ad.lo),np.abs(Ad.hi))
log=dict(xc=sys.argv[1],d=sys.argv[2],S_d=dj['S'],Sjac=Sj,Ad_max=float(Adm.max()),width_d=float((d.hi-d.lo).max()),results=[])
print('|A d| max',Adm.max(),flush=True)
for r in rs:
    t0=time.time(); V=SlabEnc(M,xc,r,jn,None); DT,info=V.run_jac(Sj,verbose=False); t=V.tail
    DTm=IA(DT.lo-I,DT.hi-I); lo=np.zeros((2*n,2*n)); hi=np.zeros((2*n,2*n))
    for i in range(2*n):
        row=(IA(A[i][:,None],A[i][:,None])*DTm).sum(0); lo[i]=row.lo; hi[i]=row.hi
    Cm=IA(I-hi,I-lo); Cabs=np.maximum(np.abs(Cm.lo),np.abs(Cm.hi)); kappa=float(_up(Cabs.sum(1).max()))
    tA=_up(absA@(2*t))*(1+1e-12); kr=_up(Cabs.sum(1)*r)*(1+1e-12)
    rhs=_up(Adm+tA+kr); ok=bool(np.all(rhs<r)) and kappa<1
    # D > 1 at the node, for every y in B
    M0=V.m0s[jn]; a,b=float(M0.lo),float(M0.hi); pts=np.linspace(a,b,41); Dmin=np.inf
    for sd in (-1,1):
        P=pts[pts*sd>=0] if np.any(pts*sd>=0) else np.array([])
        if sd<0 and a<0<b: P=np.append(P,0.0)
        if sd>0 and a<0<b: P=np.append(P,0.0)
        if len(P)==0: continue
        for m in P:
            Dv=V.WGs(M.pc[jn],V.D1(IA(np.array([m]),np.array([m]))),sd)[0]; Dmin=min(Dmin,float(Dv.lo[0]))
    far=max(abs(a),abs(b)); Lip=float(_up(V.UpsA/(V.psis_lo*_dn(2-far)))); hstep=(b-a)/40
    Dnode_lo=float(_dn(Dmin-Lip*hstep/2))
    res=dict(r=r,ok=ok,kappa=kappa,max_rhs=float(rhs.max()),max_tail_term=float(tA.max()),max_kappa_r=float(kr.max()),tail_max=info['tail_max'],
             m0_bracket=[a,b],D_node_lo=Dnode_lo,D_gt_1=bool(Dnode_lo>1),kinds=info['kinds'],secs=round(time.time()-t0))
    np.save(_out("kc2k_parts_%g_%g_r%g_S%d.npy"%(RHO,F,r,Sj)),np.vstack([Cabs.sum(1),absA@(2*t)]))
    log["results"].append(res); print(json.dumps(res),flush=True)
json.dump(log,open(_out('kc2_kraw_%g_%g_%s_%s.json'%(RHO,F,time.strftime('%H%M'),'_'.join(sys.argv[4:]))),'w'),indent=1)
