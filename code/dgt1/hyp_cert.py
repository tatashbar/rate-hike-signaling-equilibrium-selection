# Rigorous check of Theorem N' hypotheses for EVERY continuation value in the certified ball, at every grid prior p_j
# (the priors at which M_N plays the stage game).
# For Pi, X piecewise linear (the M_N unknowns), the stage game's H, G are exact window integrals (r13's WG).
#  (D-2) G' >= 0      <= min slope of X + sigma Pi >= 0                  (Lemma U; read_off z_min)
#  D_l in 1/2 + [inf Pi', sup Pi']/(2 psi*)                              (Lemma U)  -> D_l > 0, Dbar, a >= 4 Dbar(Dbar-1)
#  Delta: at most one zero, a decreasing crossing (or one sign): checked on p-cells x m-cells in interval arithmetic,
#   Delta on an m-cell [u,v] in Delta(u) + [0,v-u](1 - D_cell), D_cell = Dglob cap of (hull of ends +- Lip h/2),
#   Lip = sum|jumps of Pi'| / (psi* (2-|m|)) (as in r14).  Zero cells must form one block on which D_cell > 1.
# Usage: python3 hyp_cert.py rho f Np K r [psub msteps]
import sys,json,time,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r13_ia import IA,Dual,_up,_dn
from r13_solve import qof
from r13_krawczyk import read_off
from node_disc import NodeDisc
rho,f,Np,K,r=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5])
psub=int(sys.argv[6]) if len(sys.argv)>6 else 4; MS=int(sys.argv[7]) if len(sys.argv)>7 else 400
M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=Np,K=K,Na=2*K+1)
x=np.load('nodeN_x_%g_%g_%d_%d.npy'%(rho,f,Np,K)); n=Np
Bx=IA(x-r,x+r); ro=read_off(M,Bx)
Pi=IA(x[:n]-r,x[:n]+r); z=np.zeros((n,1)); Pd=Dual(Pi,IA(z,z)); sl=M.slopes(Pd)
s_lo=float(sl.v.lo.min()); s_hi=float(sl.v.hi.max()); psis=M.psis
Dglob=IA.c(0.5)+IA(np.array(s_lo),np.array(s_hi))/(psis*2.0)
Dbar=float(Dglob.hi); a=1.0
ds=sl.v[1:]-sl.v[:-1]; Ups=float(_up(np.maximum(np.abs(ds.lo),np.abs(ds.hi)).sum()*(1+4*n*2.2e-16)))
out=dict(rho=rho,f=f,Np=Np,K=K,r=r,z_min=ro['z_min'],D2_ok=ro['z_min']>=0,Dl_lo=float(Dglob.lo),Dbar=Dbar,
         node_cond=bool(a>=float(_up(4*Dbar*(Dbar-1)))),Dl_pos=bool(Dglob.lo>0))
EPS=1e-9
def D1(m): return Dual.const(m,1)
def enc(P,mpts,side):
    W,G,D,Dl=M.WG(Pd,sl,P,D1(IA(mpts,mpts)),side); return D.v,Dl.v
bad=[]; zero_blocks=0; t=time.time(); worst_gap=np.inf
pc=M.pc.mid
for c in range(n):
    for k in range(1):
        P=M.pc[c]; plo=phi=float(P.mid)
        cells=[]   # (lo,hi, Dl enclosure, D enclosure)
        for side in (-1,1):
            # m grid on [-2+EPS,0] or [0,2-EPS], graded toward the edge
            u=np.linspace(0,1,MS+1); pts=side*(2-EPS)*(1-(1-u)**2) if side==1 else -(2-EPS)*(1-(1-u)**2)
            pts=np.sort(pts)
            D,Dl=enc(P,pts,side)
            far=np.maximum(np.abs(pts[:-1]),np.abs(pts[1:])); h=pts[1:]-pts[:-1]
            Lip=_up(Ups/(float(psis.lo)*_dn(2-far)))
            Dc_lo=np.maximum(np.minimum(D.lo[:-1],D.lo[1:])-Lip*h*0.5,float(Dglob.lo)); Dc_hi=np.minimum(np.maximum(D.hi[:-1],D.hi[1:])+Lip*h*0.5,float(Dglob.hi))
            Dc=IA(_dn(Dc_lo),_up(Dc_hi))
            one_m=IA.c(1.0)-Dc
            dlo=IA(Dl.lo[:-1],Dl.hi[:-1])+IA(np.zeros_like(h),h)*one_m
            # also from the right end: Delta(u) = Delta(v) - (v-u)(1-D)
            dhi=IA(Dl.lo[1:],Dl.hi[1:])-IA(np.zeros_like(h),h)*one_m
            lo_=np.maximum(dlo.lo,dhi.lo); hi_=np.minimum(dlo.hi,dhi.hi)
            for i in range(len(h)): cells.append((pts[i],pts[i+1],lo_[i],hi_[i],Dc.lo[i],Dc.hi[i]))
        # edge tails [2-EPS,2] and [-2,-2+EPS]: Delta in Delta(edge pt) +- EPS*max|1-D|
        mx=float(max(abs(1-Dglob.lo),abs(Dglob.hi-1)))*EPS*1.01
        cells=[(-2.0,cells[0][0],cells[0][2]-mx,cells[0][3]+mx,float(Dglob.lo),float(Dglob.hi))]+cells+[(cells[-1][1],2.0,cells[-1][2]-mx,cells[-1][3]+mx,float(Dglob.lo),float(Dglob.hi))]
        sg=np.array([1 if cl[2]>0 else (-1 if cl[3]<0 else 0) for cl in cells])
        zi=np.where(sg==0)[0]
        ok=True; why=''
        if len(zi)==0:
            if not (np.all(sg==1) or np.all(sg==-1)): ok=False; why='sign change without zero cell'
        else:
            if not np.all(np.diff(zi)==1): ok=False; why='zero cells not contiguous'
            elif not all(cells[i][4]>1 for i in zi): ok=False; why='D not >1 on zero cells'
            elif not (np.all(sg[:zi[0]]==1) and np.all(sg[zi[-1]+1:]==-1)): ok=False; why='not a decreasing crossing'
            else: zero_blocks+=1
        if not ok: bad.append(dict(p=[plo,phi],why=why,zero_cells=[(cells[i][0],cells[i][1],round(cells[i][4],4),round(cells[i][5],4)) for i in zi][:6]))
out.update(priors=n,m_cells_per_side=MS,zero_crossing_cells=zero_blocks,failures=len(bad),fail_examples=bad[:5],secs=round(time.time()-t))
out['all_ok']=bool(out['D2_ok'] and out['node_cond'] and out['Dl_pos'] and len(bad)==0)
print(json.dumps(out),flush=True); json.dump(out,open('hyp_cert_%g_%g_%d_%d.json'%(rho,f,Np,K),'w'),indent=1)
