# Slab version of var_enc for the node prior (CERT.md Step 5f).
# On the ball B = x +- r (sup norm), the node m0(y) of the node prior moves by about bk r / |1 - D|, and an axis-aligned
# box enclosure has to follow all of it at once.  We split B by the position of the node:
#     S_i = { y in B : m0(y) in C_i },   C_i a cell of a partition of the possible m0 range.
# For fixed (p, m), Delta is affine in Pi (F1 of var_enc):  Delta(m; y) = Delta(m; x) + sum_k Delta_k(m) dPi_k.
# Fix a vector g (here Delta_k at the centre of C_i).  On S_i, Delta(m0; y) = 0 gives
#     g . dPi  in  I_i = -Delta(C_i; x) + [-E(C_i), E(C_i)],   E(M) = sum_k |Delta_k(M) - g_k| r_k,
# and then for every m:
#     Delta(m; y)  in  Delta(m; x) + I_i + [-E(m), E(m)].
# This is intersected with the plain box value.  Near C_i, E is small, so Delta, and with it lambda, mu and the node's
# position, are tight.  Every other quantity (D, slopes, Lipschitz constants, the anchored priors) keeps the plain
# ball enclosure, so the result encloses DT~ over S_i.  The union of the S_i is B when the C_i cover the m0 range
# of B (m0 is unique on B: Delta is strictly decreasing where it can vanish, checked by hyp_cert on the ball).
import sys,json,time,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from r13_ia import IA,Dual,_up,_dn
from var_enc import VarEnc
class SlabEnc(VarEnc):
    def __init__(s,M,x,r,jn,cell):
        VarEnc.__init__(s,M,x,r)
        n=M.n; s.jn=jn; s.pn=float(M.pc[jn].mid); s.cell=cell
        s.rho=_up(np.broadcast_to(np.asarray(r,float),(2*n,))[:n]*(1+1e-9))
        z=np.zeros((n,1)); s.Pd0=Dual(IA.c(np.asarray(x[:n],float)),IA(z,z)); s.sl0=M.slopes(s.Pd0)
        e=np.eye(n); s.Pd0V=Dual(IA.c(np.asarray(x[:n],float)),IA(e,e)); s.sl0V=M.slopes(s.Pd0V)
        p=M.pc[jn]
        if cell is None:      # whole ball: g = 0, I = {0}; Delta(m; y) in Delta(m; x) +- sum_k |Delta_k(m)| r_k
            s.g=np.zeros(n); s.I=(0.0,0.0); s.Dom=IA.c(1.0)-s.Dglob; s.cell=None; return
        mc=0.5*(cell[0]+cell[1])
        sd=1 if mc>0 else -1
        if mc==0: mc=1e-12; sd=1
        s.g=M.WG(s.Pd0V,s.sl0V,p,Dual.const(IA(np.array([mc]),np.array([mc])),n),sd)[3].g.mid[0].copy()
        # I_i = -Delta(C_i; x) +- E(C_i), C_i split at 0 if needed.  Interval-m evaluation of WG is far too wide, so
        # on a cell [a,b]: Delta(m; x) in Delta(a; x) + [0,h](1 - Dglob), intersected from b (Delta' = 1 - D), and
        # Delta_k(m) in Delta_k(c) + [-h/2, h/2] dDelta_k/dm([a,b]) (var_enc.dgrads_m), c the cell midpoint.
        s.Dom=IA.c(1.0)-s.Dglob
        lo=np.inf; hi=-np.inf
        for a,b,sd in [(cell[0],min(cell[1],0.0),-1),(max(cell[0],0.0),cell[1],1)]:
            if not b>a: continue
            a_=a if a!=0 else 1e-300*sd; b_=b if b!=0 else 1e-300*sd
            cv,E=s._cellaff(p,a_,b_,sd)
            lo=min(lo,float(_dn(-cv.hi-E))); hi=max(hi,float(_up(-cv.lo+E)))
        s.I=(lo,hi)
    def _cellaff(s,p,a,b,sd):
        h=_up(b-a)
        ca,_=s._aff(p,IA(np.array([a]),np.array([a])),sd); cb,_=s._aff(p,IA(np.array([b]),np.array([b])),sd)
        H=IA(np.array(0.0),np.array(h)); om=s.Dom
        e1=IA(ca.lo,ca.hi)+H*om; e2=IA(cb.lo,cb.hi)-H*om
        cv=IA(np.array(max(float(e1.lo[0]),float(e2.lo[0]))),np.array(min(float(e1.hi[0]),float(e2.hi[0]))))
        mc=0.5*(a+b); n=s.M.n
        LV=s.M.WG(s.Pd0V,s.sl0V,p,Dual.const(IA(np.array([mc]),np.array([mc])),n),sd)[3]
        _,dL=s.dgrads_m(p,IA(np.array([a]),np.array([b])),sd)
        half=_up(h*0.5); slo=LV.g.lo[0]-half*np.maximum(np.abs(dL.lo[0]),np.abs(dL.hi[0])); shi=LV.g.hi[0]+half*np.maximum(np.abs(dL.lo[0]),np.abs(dL.hi[0]))
        d=np.maximum(np.abs(slo-s.g),np.abs(shi-s.g))
        E=float(_up((d*s.rho).sum()*(1+1e-12)))
        return cv,E
    def _aff(s,p,mI,side):
        """Delta(mI; x) (IA) and E(mI) (float array) for interval m-values mI."""
        n=s.M.n
        _,_,_,L0=s.M.WG(s.Pd0,s.sl0,p,Dual.const(mI,1),side)
        _,_,_,LV=s.M.WG(s.Pd0V,s.sl0V,p,Dual.const(mI,n),side)
        d=np.maximum(np.abs(LV.g.lo-s.g[None,:]),np.abs(LV.g.hi-s.g[None,:]))
        E=_up((d*s.rho[None,:]).sum(1)*(1+1e-12))
        return L0.v,E
    def WGs(s,p,m,side):
        """Box values of D and Delta at point m-values: plain box evaluation intersected with the affine forms
        D(m; y) in D(m; x) +- sum_k |D_k(m)| r_k and, at every prior, Delta(m; y) in Delta(m; x) +- sum_k |Delta_k(m)| r_k;
        at the node prior (slab), Delta(m; y) in Delta(m; x) + I_i +- sum_k |Delta_k(m) - g_k| r_k."""
        D,Dl=VarEnc.WGs(s,p,m,side)
        mv=m.v
        if np.any(mv.hi>mv.lo): return D,Dl          # affine form used at point m only (WG at interval m is too wide)
        N=mv.lo.shape[0]; n=s.M.n
        Dlo=D.lo.copy(); Dhi=D.hi.copy(); Llo=Dl.lo.copy(); Lhi=Dl.hi.copy()
        node=abs(float(p.mid)-s.pn)<1e-14 and s.cell is not None
        for c0 in range(0,N,1500):
            sl=slice(c0,min(N,c0+1500)); mI=IA(mv.lo[sl],mv.hi[sl])
            _,_,D0,L0=s.M.WG(s.Pd0,s.sl0,p,Dual.const(mI,1),side)
            _,_,DV,LV=s.M.WG(s.Pd0V,s.sl0V,p,Dual.const(mI,n),side)
            dD=np.maximum(np.abs(DV.g.lo),np.abs(DV.g.hi)); ED=_up((dD*s.rho[None,:]).sum(1)*(1+1e-12))
            Dlo[sl]=np.maximum(Dlo[sl],_dn(D0.v.lo-ED)); Dhi[sl]=np.minimum(Dhi[sl],_up(D0.v.hi+ED))
            gg=s.g if node else 0.0
            dL=np.maximum(np.abs(LV.g.lo-gg),np.abs(LV.g.hi-gg)); EL=_up((dL*s.rho[None,:]).sum(1)*(1+1e-12))
            I=s.I if node else (0.0,0.0)
            Llo[sl]=np.maximum(Llo[sl],_dn(L0.v.lo+I[0]-EL)); Lhi[sl]=np.minimum(Lhi[sl],_up(L0.v.hi+I[1]+EL))
        if np.any(Llo>Lhi) or np.any(Dlo>Dhi): raise ValueError('empty intersection (slab empty?)')
        return IA(Dlo,Dhi),IA(Llo,Lhi)

    def local_mx(s,j,sstar,M0,N=400):
        """Upper bound, valid for every y in the ball, on |1 - D(m; y)| = |dDelta/dm| for m between s* and the node
        bracket M0: D at N+1 points with its exact affine form (WGs), plus the m-Lipschitz bound UpsA/(psis (2-|m|))
        times half the spacing.  Used by var_enc's node-tail bound in place of the global max."""
        M=s.M; p=M.pc[j]; a=min(sstar,float(M0.lo)); b=max(sstar,float(M0.hi)); pts=np.linspace(a,b,N+1); worst=0.0
        for sd in (-1,1):
            P=pts[pts*sd>=0]
            if a<0<b: P=np.append(P,0.0)
            if len(P)==0: continue
            D=s.WGs(p,s.D1(IA(P,P)),sd)[0]
            worst=max(worst,float(np.max(np.maximum(np.abs(1.0-D.lo),np.abs(D.hi-1.0)))))
        far=max(abs(a),abs(b)); Lip=float(_up(s.UpsA/(s.psis_lo*_dn(2-far))))
        return float(_up(worst+Lip*(b-a)/N*0.5*(1+1e-9)))
