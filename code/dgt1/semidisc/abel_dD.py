# Abel-summation enclosure of dD/dm over (p-cell x m-cells): W = sum_j inc_j F(sigma_j), inc_j = s_j - s_{j-1} (s_{-1}=s_{n-1}=0),
# so W' = sum_j inc_j F'(sigma_j) sigma_j' (side -1) and sum_j (-inc_j) F'(sigma_j) sigma_j' (side +1); clipped nodes give 0,
# nodes whose sigma interval meets a clip boundary give the hull with 0 (Clarke derivative of a Lipschitz function).
import numpy as np
from r13_ia import IA,_up,_dn
def dD_abel(M,sl,pa,pb,mlo,mhi,side):
    s=sl.v; n=s.lo.shape[0]+1
    inc_lo=np.empty(n); inc_hi=np.empty(n)
    inc_lo[0]=s.lo[0]; inc_hi[0]=s.hi[0]
    d=s[1:]-s[:-1]; inc_lo[1:n-1]=d.lo; inc_hi[1:n-1]=d.hi
    inc_lo[n-1]=-s.hi[n-2]; inc_hi[n-1]=-s.lo[n-2]
    inc=IA(inc_lo[None,:],inc_hi[None,:])
    y=IA(M.pc.lo[None,:],M.pc.hi[None,:])*M.R.inv()
    m=IA(mlo[:,None],mhi[:,None]); P=IA(np.array(pa),np.array(pb))
    if side==-1:
        den=m+2.0; sig=((-y)+P+m+1.0)*den.inv(); sp=(y-P+1.0)*(den*den).inv(); sgn=1.0
    else:
        den=(-m)+2.0; sig=(y-P-m+1.0)*den.inv(); sp=(y-P-1.0)*(den*den).inv(); sgn=-1.0
    # sign of sigma' is fixed wherever sigma<=1 (side -1: y>=p-1 <=> sigma<=1 gives sigma'>=0; side +1: y<=p+1 <=> sigma<=1 gives sigma'<=0),
    # and where sigma>1 the term is 0, so sigma' may be intersected with that sign (removes rounding at the window's far end)
    sp=IA(np.maximum(sp.lo,0.0),sp.hi) if side==-1 else IA(sp.lo,np.minimum(sp.hi,0.0))
    cl=np.clip(sig.lo,0,1); ch=np.clip(sig.hi,0,1)
    Fp=IA(2*(1-ch),2*(1-cl))
    t=inc*Fp*sp*sgn
    out=(sig.hi<=0)|(sig.lo>=1); part=(~out)&((sig.lo<0)|(sig.hi>1))
    tlo=np.where(out,0.0,np.where(part,np.minimum(t.lo,0.0),t.lo)); thi=np.where(out,0.0,np.where(part,np.maximum(t.hi,0.0),t.hi))
    W=IA(tlo,thi).sum(1)
    # a sum of terms that are all >=0 (<=0) is >=0 (<=0): drop the outward rounding of the sum at 0
    W=IA(np.where(np.all(tlo>=0,axis=1),np.maximum(W.lo,0.0),W.lo),np.where(np.all(thi<=0,axis=1),np.minimum(W.hi,0.0),W.hi))
    nn=np.all(tlo>=0,axis=1); np_=np.all(thi<=0,axis=1)
    out=W*(M.bk*M.R*0.5)          # bk*R/2 > 0, so the sign survives the scaling
    return IA(np.where(nn,np.maximum(out.lo,0.0),out.lo),np.where(np_,np.minimum(out.hi,0.0),out.hi))
