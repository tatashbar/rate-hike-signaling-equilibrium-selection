"""Read-off on the Krawczyk box of M'_N: at every node prior p_j and for every type m in [-3,3] (continuum, adaptive interval cover),
certify Assumption NL:  0 < Dl = s + (beta/kappa) dE[Pi|m]/dm < 1  and  G' = dE[X|m]/dm + sigma dE[Pi|m]/dm >= 0 (here > 0).
Regions: |m| <= 1 uses N/S0 (S0 >= 1/2 there); 1 <= |m| <= 3 - delta uses the closed forms of edgeE; on the sliver 3 - delta <= |m| <= 3 the
support of e given m lies in one cell, where dE/dm = B/3 exactly (B the cell's slope in e).   python3 -I readoff.py J K a_num a_den"""
import sys, json, time, numpy as np
import os; HERE=os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode=True; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from ia import IA, Dual, stack, _up, _dn
from mn13 import Model, C, envpar, envtag
J,K=int(sys.argv[1]),int(sys.argv[2]); a=Fr(int(sys.argv[3]),int(sys.argv[4]))
tag='J%d_K%d_a%d_%d'%(J,K,a.numerator,a.denominator)+envtag()
M=Model(a=a,J=J,K=K,**envpar()); x=np.load(os.path.join(HERE,'x_%s.npy')%tag); kr=json.load(open(os.path.join(HERE,'kraw_%s.json')%tag)); assert kr['pass_']; r=kr['r']
lo,hi=_dn(x-r),_up(x+r)
def full(l,h):
    E=M.E; return IA(E.clip(0)@l-(-E).clip(0)@h, E.clip(0)@h-(-E).clip(0)@l)
PF=Dual(full(lo[:J],hi[:J]),IA(np.zeros((M.N,1)),np.zeros((M.N,1))))
XF=Dual(full(lo[J:],hi[J:]),IA(np.zeros((M.N,1)),np.zeros((M.N,1))))
def _dE(Vd,p_f,md,reg):
    if reg==0:
        Nv,Nd,S0,S0d=M.condE(Vd,p_f,md); return (Nd*S0-Nv*S0d)/(S0*S0)
    return M.edgeE(Vd,p_f,md,reg)[1]
def dE(Vd,p_f,m,reg):
    """m: IA (n,) -> IA (n,) enclosure of dE[V|m]/dm over each m-interval: plain evaluation intersected with the centered form
    dE(mhat) + dE_m(M)(M - mhat), dE_m from a Dual in m (mean value theorem; Clarke at kinks)."""
    z=np.zeros(m.lo.shape+(1,)); o=np.ones(m.lo.shape+(1,))
    plain=_dE(Vd,p_f,Dual(m,IA(z,z)),reg).v
    mh=IA.c(m.mid); pt=_dE(Vd,p_f,Dual(mh,IA(z,z)),reg).v
    dd=_dE(Vd,p_f,Dual(m,IA(o,o)),reg).g; cv=pt+IA(dd.lo[...,0],dd.hi[...,0])*(m-mh)
    lo=np.maximum(plain.lo,cv.lo); hi=np.minimum(plain.hi,cv.hi); assert np.all(lo<=hi)
    return IA(lo,hi)
def cellB(Vd,p_f,which):
    cl=M.cells(p_f); c=cl[-1][0] if which>0 else cl[0][0]
    return (Vd.v[c+1]-Vd.v[c])*(M.R/M.dp)*C(Fr(1,M.n2+1))
t0=time.time(); out=[]; bk=M.bk; s3=M.sh
worst=dict(Dl_lo=9.,Dl_hi=-9.,Gp_lo=9.,boxes=0)
for j in range(1,J+1):
    p_f=M.dp_f*j; cl=M.cells(p_f)
    eb=sorted(set([e for _,e,_ in cl]+[e for _,_,e in cl]))
    dlt_hi=min(Fr(1,50),1-max(e for e in eb if e<1)); dlt_lo=min(Fr(1,50),min(e for e in eb if e>-1)+1)
    e1=Fr(M.n2-1); regs=[(-e1,e1,0),(e1,M.W-dlt_hi,1),(-M.W+dlt_lo,-e1,-1)]
    for A_,B_,reg in regs:
        n0=400; grid=[A_+(B_-A_)*Fr(i,n0) for i in range(n0+1)]
        pend=[(C(grid[i]).lo,C(grid[i+1]).hi) for i in range(n0)]
        for depth in range(40):
            if not pend: break
            m=IA(np.array([u for u,_ in pend]),np.array([v for _,v in pend]))
            dp=dE(PF,p_f,m,reg); dx=dE(XF,p_f,m,reg)
            Dl=dp*bk+s3; Gp=dx+dp*M.sg
            ok=(Dl.lo>0)&(Dl.hi<1)&(Gp.lo>0)&(Gp.hi-Gp.lo<0.005)&(Dl.hi-Dl.lo<0.02); worst['boxes']+=len(pend)
            for i in np.where(ok)[0]:
                worst['Dl_lo']=min(worst['Dl_lo'],Dl.lo[i]); worst['Dl_hi']=max(worst['Dl_hi'],Dl.hi[i]); worst['Gp_lo']=min(worst['Gp_lo'],Gp.lo[i])
            nxt=[]
            for i in np.where(~ok)[0]:
                u,v=pend[i]; c=0.5*(u+v); nxt+= [(u,c),(c,v)]
            pend=nxt
        if pend: raise SystemExit('FAIL j=%d region %d: %d boxes left'%(j,reg,len(pend)))
    for side in (1,-1):
        Bp=cellB(PF,p_f,side); Bx=cellB(XF,p_f,side); Dl=Bp*bk+s3; Gp=Bx+Bp*M.sg
        assert Dl.lo>0 and Dl.hi<1 and Gp.lo>0, ('sliver',j,side)
        worst['Dl_lo']=min(worst['Dl_lo'],float(Dl.lo)); worst['Dl_hi']=max(worst['Dl_hi'],float(Dl.hi)); worst['Gp_lo']=min(worst['Gp_lo'],float(Gp.lo))
worst['secs']=time.time()-t0; worst['tag']=tag; worst['NL_certified']=True
print(json.dumps(worst,indent=1)); json.dump(worst,open(os.path.join(HERE,'readoff_%s.json')%tag,'w'),indent=1)
