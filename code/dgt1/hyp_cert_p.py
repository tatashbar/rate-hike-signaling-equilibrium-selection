# Off-grid extension of hyp_cert.py: the Delta zero structure required by Theorem N' is checked for EVERY prior p in
# [-Pbar, Pbar] (not only at grid priors), for every continuation value in the certified ball (radius r around xhat).
# p is covered by cells [pa, pb]; on each cell W, G, D, Delta are evaluated with p as an interval (r13's WG accepts an
# interval prior), m-cells as in hyp_cert (Taylor form Delta(u) + [0,h](1 - D_cell), intersected from both ends,
# D_cell = Dglob cap of the hull of the ends widened by Lip h/2; Lip is p-independent).  A cell whose test fails is
# bisected (up to a depth limit); any cell that still fails is reported with its m-structure.
# Test per p-cell: either Delta has one sign on [-2,2], or the cells that may contain a zero form ONE contiguous block,
# with D_cell > 1 on the block, + on the left and - on the right (a single decreasing crossing at a node).
# The edge tails |m| in [2-EPS, 2] are covered as in hyp_cert.
# Usage: python3 hyp_cert_p.py rho f Np K r [pcells depth msteps]
import sys,json,time,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r13_ia import IA,Dual,_up,_dn
from r13_solve import qof
from node_disc import NodeDisc
rho,f,Np,K,r=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5])
PC=int(sys.argv[6]) if len(sys.argv)>6 else 600; DEPTH=int(sys.argv[7]) if len(sys.argv)>7 else 10; MS=int(sys.argv[8]) if len(sys.argv)>8 else 400
import os; XF=os.environ.get('XFILE','nodeN_x_%g_%g_%d_%d.npy'%(rho,f,Np,K))
M=NodeDisc(rho=Fr(rho).limit_denominator(100),q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(XF); n=Np
Pi=IA(_dn(x[:n]-r),_up(x[:n]+r)); z=np.zeros((n,1)); Pd=Dual(Pi,IA(z,z)); sl=M.slopes(Pd)
psis=M.psis; Dglob=IA.c(0.5)+IA(np.array(float(sl.v.lo.min())),np.array(float(sl.v.hi.max())))/(psis*2.0)
ds=sl.v[1:]-sl.v[:-1]; Ups=float(_up(np.maximum(np.abs(ds.lo),np.abs(ds.hi)).sum()*(1+4*n*2.2e-16)))
EPS=1e-9
u=np.linspace(0,1,MS+1); half=(2-EPS)*(1-(1-u)**2)
PTS={1:np.sort(half),-1:np.sort(-half)}
PCL=M.pc.lo; PCH=M.pc.hi; SLlo=sl.v.lo; SLhi=sl.v.hi; Rlo=float(M.R.lo); Rhi=float(M.R.hi)
RL=lambda x: min(Rlo*x,Rhi*x)-1e-12; RH=lambda x: max(Rlo*x,Rhi*x)+1e-12
cD=1.0/(psis*2.0)
def Dwin(ylo,yhi):
    # D for any m whose window (in Pi-space) lies inside [ylo,yhi]: 1/2 + c*hull(slopes of cells meeting it), with 0 if the window leaves the grid
    k=np.where((PCH[1:]>=ylo)&(PCL[:-1]<=yhi))[0]
    lo=float(SLlo[k].min()) if len(k) else 0.0; hi=float(SLhi[k].max()) if len(k) else 0.0
    if ylo<PCL[0] or yhi>PCH[-1]: lo=min(lo,0.0); hi=max(hi,0.0)
    d=IA.c(0.5)+IA(np.array(lo),np.array(hi))*cD
    return float(d.lo),float(d.hi)
def cells_of(P):
    pa=float(P.lo); pb=float(P.hi); cells=[]
    E2,Em2=M.edges(Pd,P); E2=E2.v; Em2=Em2.v
    for side in (-1,1):
        pts=PTS[side]
        W,G,D,Dl=M.WG(Pd,sl,P,Dual.const(IA(pts,pts),1),side); D=D.v; Dl=Dl.v
        far=np.maximum(np.abs(pts[:-1]),np.abs(pts[1:])); h=pts[1:]-pts[:-1]
        Lip=_up(Ups/(float(psis.lo)*_dn(2-far)))
        Dlo=np.maximum(np.minimum(D.lo[:-1],D.lo[1:])-Lip*h*0.5,float(Dglob.lo)); Dhi=np.minimum(np.maximum(D.hi[:-1],D.hi[1:])+Lip*h*0.5,float(Dglob.hi))
        # nested-window bound (windows shrink toward |m|=2): side +1 cell [u,v] -> window(u)=[R(pa+u-1),R(pb+1)]; side -1 cell [u,v] -> window(v)=[R(pa-1),R(pb+v+1)]
        for i in range(len(h)):
            u_,v_=pts[i],pts[i+1]
            if side==1: wl,wh=RL(pa+u_-1),RH(pb+1)
            else: wl,wh=RL(pa-1),RH(pb+v_+1)
            a_,b_=Dwin(min(wl,wh),max(wl,wh)); Dlo[i]=max(Dlo[i],a_); Dhi[i]=min(Dhi[i],b_)
        Dc=IA(_dn(Dlo),_up(Dhi))
        om=IA.c(1.0)-Dc; H0=IA(np.zeros_like(h),h)
        a=IA(Dl.lo[:-1],Dl.hi[:-1])+H0*om; b=IA(Dl.lo[1:],Dl.hi[1:])-H0*om
        lo_=np.maximum(a.lo,b.lo); hi_=np.minimum(a.hi,b.hi)
        cs=[(pts[i],pts[i+1],lo_[i],hi_[i],Dc.lo[i],Dc.hi[i]) for i in range(len(h))]
        # edge cell between +-(2-EPS) and +-2: Delta(+-2) from the edge formula, D from the nested window at +-(2-EPS)
        if side==1:
            u_=pts[-1]; wl,wh=RL(pa+u_-1),RH(pb+1); dlo,dhi=Dwin(min(wl,wh),max(wl,wh)); dlo=max(dlo,float(Dglob.lo)); dhi=min(dhi,float(Dglob.hi))
            om=IA(np.array(1-dhi),np.array(1-dlo)); H=IA(np.array(0.0),np.array(2.0-u_))
            A=IA(np.array(Dl.lo[-1]),np.array(Dl.hi[-1]))+H*om; B=IA(np.array(float(E2.lo)),np.array(float(E2.hi)))-H*om
            cs=cs+[(u_,2.0,max(float(A.lo),float(B.lo)),min(float(A.hi),float(B.hi)),dlo,dhi)]
        else:
            v_=pts[0]; wl,wh=RL(pa-1),RH(pb+v_+1); dlo,dhi=Dwin(min(wl,wh),max(wl,wh)); dlo=max(dlo,float(Dglob.lo)); dhi=min(dhi,float(Dglob.hi))
            om=IA(np.array(1-dhi),np.array(1-dlo)); H=IA(np.array(0.0),np.array(v_+2.0))
            A=IA(np.array(float(Em2.lo)),np.array(float(Em2.hi)))+H*om; B=IA(np.array(Dl.lo[0]),np.array(Dl.hi[0]))-H*om
            cs=[(-2.0,v_,max(float(A.lo),float(B.lo)),min(float(A.hi),float(B.hi)),dlo,dhi)]+cs
        cells+=cs
    return cells
def test(pa,pb):
    cells=cells_of(IA(np.array(pa),np.array(pb)))
    sg=np.array([1 if c[2]>0 else (-1 if c[3]<0 else 0) for c in cells]); zi=np.where(sg==0)[0]
    if len(zi)==0:
        return (np.all(sg==1) or np.all(sg==-1)),'one sign' if (np.all(sg==1) or np.all(sg==-1)) else 'sign change without zero cell',None
    if not np.all(np.diff(zi)==1): return False,'zero cells not contiguous',[(cells[i][0],cells[i][1]) for i in zi][:4]
    if not all(cells[i][4]>1 for i in zi): return False,'D not >1 on zero cells',[(round(cells[i][0],4),round(cells[i][4],5)) for i in zi][:4]
    if not (np.all(sg[:zi[0]]==1) and np.all(sg[zi[-1]+1:]==-1)): return False,'not a decreasing crossing',None
    return True,'node',None
Pb=float(M.Pb.hi); t=time.time()
if os.environ.get('VALIDATE'):
    rng=np.random.default_rng(0); bad=0; tot=0
    for it in range(int(os.environ['VALIDATE'])):
        w=rng.choice([0.002,0.02]); pa=rng.uniform(-Pb,Pb-w); pb=pa+w; cs=cells_of(IA(np.array(pa),np.array(pb)))
        for c in [cs[0],cs[-1]]+[cs[j] for j in rng.integers(0,len(cs),20)]:
            pp=rng.uniform(pa,pb); mm=rng.uniform(c[0],c[1]); mm=min(max(mm,-2+1e-12),2-1e-12); sd=1 if mm>0 else -1
            if mm==0: continue
            W_,G_,D_,Dl_=M.WG(Pd,sl,IA(np.array(pp),np.array(pp)),Dual.const(IA(np.array([mm]),np.array([mm])),1),sd)
            dv=float(D_.v.mid[0]); lv=float(Dl_.v.mid[0]); tot+=1
            if not (c[4]-1e-9<=dv<=c[5]+1e-9 and c[2]-1e-9<=lv<=c[3]+1e-9): bad+=1; print('BAD',pa,pb,c,mm,dv,lv)
    print('validate',tot,'bad',bad); sys.exit()
edges=np.linspace(-Pb,Pb,PC+1); edges[0]=-Pb; edges[-1]=Pb
stack=[(edges[i],edges[i+1],0) for i in range(PC)]
nok=0; nnode=0; fails=[]; mind=0
while stack:
    pa,pb,d=stack.pop()
    ok,why,ex=test(pa,pb)
    if ok:
        nok+=1; nnode+=(why=='node'); mind=max(mind,d)
    elif d<DEPTH:
        c=0.5*(pa+pb); stack+= [(pa,c,d+1),(c,pb,d+1)]
    else: fails.append(dict(p=[pa,pb],why=why,ex=ex))
iv=sorted(e['p'] for e in fails); merged=[]
for a,b in iv:
    if merged and a<=merged[-1][1]+1e-15: merged[-1][1]=max(merged[-1][1],b)
    else: merged.append([a,b])
out=dict(fail_intervals=merged,fail_measure=sum(b-a for a,b in merged),rho=rho,f=f,Np=Np,K=K,r=r,x=XF,p_cells_initial=PC,depth_limit=DEPTH,m_cells_per_side=MS,cells_passed=nok,node_cells=nnode,max_depth_used=mind,
         failures=len(fails),fail_examples=fails[:6],Dglob=[float(Dglob.lo),float(Dglob.hi)],secs=round(time.time()-t),all_priors_ok=len(fails)==0)
print(json.dumps(out),flush=True); json.dump(out,open('hyp_cert_p_%g_%g_%d_%d.json'%(rho,f,Np,K),'w'),indent=1)
