# Exact-interval D1 test for G(B,C,a): each type's gain set at rate r is an interval in m.
import numpy as np
def d1_rate(B,C,a,zs,U,r,lo,hi,tol=1e-12):
    D=B-C; k2=B*B+a*C*C
    c=((B+a*C)*r-a*C*zs)/k2
    gam=U-a*(D*r-B*zs)**2/k2
    pos=gam>tol
    rho=np.sqrt(np.maximum(gam,0)/k2)
    Lw=c-rho; Rw=c+rho                 # open strict-gain intervals (untruncated)
    A=np.maximum(lo,Lw); Bz=np.minimum(hi,Rw)
    nonempty=pos&(A<=Bz)
    if not nonempty.any(): return dict(anygain=False,deterred=True,surv=None)
    # z deleted iff exists z' (nonempty, != z) with Lw'<A_z-tol and Rw'>Bz_z+tol
    idx=np.where(nonempty)[0]
    order=idx[np.argsort(Lw[idx])]
    Ls=Lw[order]; Rs=Rw[order]
    pm=np.maximum.accumulate(Rs)
    surv=[]
    for i in idx:
        j=np.searchsorted(Ls,A[i]-tol,side='left')   # z' with Lw' < A_i - tol
        if j==0 or pm[j-1]<=Bz[i]+tol: surv.append(i)
    # types with empty gain set are deleted (some type has nonempty set)
    surv=np.array(surv)
    if len(surv)==0: zlo,zhi=lo,hi
    else: zlo,zhi=zs[surv].min(),zs[surv].max()
    # deterring means in [zlo,zhi]: m outside all open intervals (Lw,Rw) of nonempty types
    iv=sorted(zip(Lw[idx],Rw[idx]))
    # merge
    merged=[]
    for l,rr in iv:
        if merged and l<merged[-1][1]: merged[-1][1]=max(merged[-1][1],rr)
        else: merged.append([l,rr])
    # find a point in [zlo,zhi] not in union of open intervals
    pts=[zlo]+[x[1] for x in merged]
    det=None
    for p in pts:
        if zlo-1e-15<=p<=zhi+1e-15 and not any(l+tol<p<rr-tol for l,rr in merged): det=p; break
    return dict(anygain=True,deterred=det is not None,det=det,surv=(zlo,zhi,len(surv)))

def d2_rate(B,C,a,zs,U,r,lo,hi,tol=1e-12):
    """Universal-divinity/D2 test: survivors are types that are the only weak gainers at some belief.
    With interval gain sets these are the types whose interval ends at an interior boundary point of the union."""
    D=B-C; k2=B*B+a*C*C
    c=((B+a*C)*r-a*C*zs)/k2
    gam=U-a*(D*r-B*zs)**2/k2
    ok=gam>tol
    if not ok.any(): return dict(deterred=True,surv=None)
    rho=np.sqrt(np.maximum(gam,0)/k2); Lw=c-rho; Rw=c+rho
    idx=np.where(ok)[0]
    iv=sorted(zip(Lw[idx],Rw[idx],idx))
    merged=[]
    for l,rr,i in iv:
        if merged and l<merged[-1][1]:
            if rr>merged[-1][1]: merged[-1][1]=rr; merged[-1][3]=i
        else: merged.append([l,rr,i,i])
    # boundary points strictly inside (lo,hi): left ends with owner merged[k][2], right ends owner merged[k][3]
    surv=[]
    for l,rr,il,ir in merged:
        if lo<l<hi: surv.append(il)
        if lo<rr<hi: surv.append(ir)
    if not surv:
        # union boundaries only at lo/hi: if union covers [lo,hi] nobody is deterred; else all deleted -> any belief
        cover=any(l<lo and rr>hi for l,rr,_,_ in merged)
        return dict(deterred=not cover,surv=None)
    zsv=zs[surv]; zlo,zhi=zsv.min(),zsv.max()
    pts=[zlo,zhi]+[x[1] for x in merged]+[x[0] for x in merged]
    for p in pts:
        if zlo-1e-15<=p<=zhi+1e-15 and not any(l+tol<p<rr-tol for l,rr,_,_ in merged):
            return dict(deterred=True,surv=(zlo,zhi,len(surv)),det=p)
    return dict(deterred=False,surv=(zlo,zhi,len(surv)))
