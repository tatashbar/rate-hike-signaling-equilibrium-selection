# Round 12: Proposition T* (both path kinds) in interval arithmetic (mpmath.iv), a = 1.
# Anchored part uses the proof of round12.md §3 (Lemma Tr proved there), amplitude lambda_max - 1/2.
import sys, math
sys.path.insert(0,'.')
from fractions import Fraction as Fr
from mpmath import iv, mpf
iv.dps=30
from r10_cone import cone, lstar_up, qstar, qM
b,k,a=Fr(99,100),Fr(1,10),Fr(1)
def run_exact(rho,f,eps,iters=40):
    rr=Fr(str(rho)); psis=k/(b*rr)
    qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,1.0)[0]; q=Fr(qm+f*(qs-qm)).limit_denominator(10**9)
    lam_hi=Fr(1); res=None
    for _ in range(iters):
        r=cone(rr,q,a/(1+a),lam_hi,eps,eps)
        if r is None: return None
        res=r; S=r[0]
        if S>=psis: return None
        new=lstar_up(Fr(1,2)+S/(2*psis))
        if new>=lam_hi: break
        lam_hi=Fr(new).limit_denominator(10**12)+Fr(1,10**12)
    S,L,z=res
    if not (S<psis and L>-psis and z>=0): return None
    return S/psis, L/psis
def I(x): return iv.mpf([x.numerator,x.numerator])/x.denominator if isinstance(x,Fr) else iv.mpf(x)
def lstar(D): return (1-2*D+iv.sqrt(1+4*D-4*D*D))/(4*(1-D))
def dlstar(D):
    r=iv.sqrt(1+4*D-4*D*D); N=1-2*D+r; Np=-2+(2-4*D)/r
    return (Np*(1-D)+N)/(4*(1-D)**2)
def up(x): return x.b
def lo(x): return x.a
def h(u): return -u-iv.log(1-u)
def hinv_lo(y):
    """largest float u with h(u) <= y certified (lower bound for h^{-1}(y)); y a float >= 0."""
    if y<=0: return mpf(0)
    l,r=0.0,1.0-1e-15
    for _ in range(80):
        m=(l+r)/2
        if up(h(iv.mpf(m)))<=y: l=m
        else: r=m
    return mpf(l)
def bounds(rho,S_psi,L_psi,U,nt=400,ntau=600,verbose=False):
    """S_psi,L_psi exact Fractions; U = Upsilon/psi* (float). Returns (tz_upper, anch_upper) as floats (certified upper bounds)."""
    rho=Fr(str(rho)); S=I(S_psi); L=I(L_psi); U=iv.mpf(U)
    Dmin=iv.mpf(1)/2+L/2; Dmax=iv.mpf(1)/2+S/2
    if not (lo(Dmin)>0 and up(Dmax)<1): return math.inf,math.inf
    lmin=lstar(iv.mpf(Dmin.a)); lmax=lstar(iv.mpf(Dmax.b))    # lambda* increasing in D
    wmin_s=2*lmin-1; wmax=2*lmax-1
    # L_lambda: max of dlstar over [Dmin.a, Dmax.b], by subintervals
    n=200; Da,Db=Dmin.a,Dmax.b; Ll=mpf(0)
    for i in range(n):
        seg=iv.mpf([Da+(Db-Da)*i/n, Da+(Db-Da)*(i+1)/n]); Ll=max(Ll,up(dlstar(seg)))
    Ll=iv.mpf(Ll)
    TVV=2*U; TVD=iv.mpf(3)/2*U; Vmax=S
    PhiD=lambda w:(1+w*w)/(2*w)
    tz=iv.mpf(1)/10*(TVV*PhiD(iv.mpf(wmin_s.a))+Vmax*Ll*TVD)
    # ---- anchored ----
    da=S/(1-I(rho))-1
    if up(da)<=0: return float(up(tz)),0.0
    da=iv.mpf([0,up(da)])
    oneD=1-Dmin                      # 1 - D_min (interval)
    x=iv.mpf(up(da/oneD))            # upper bound for x (larger x -> smaller tau_lb: conservative)
    c=1/wmax+1-Dmax; gam=1+Dmin*(1/(wmax*wmax)-1); c0=iv.mpf(min(lo(c),lo(gam)))
    Psip=1+2*wmax*oneD
    Dl=lo(Dmin); ws_lo=lo(wmin_s); ws_hi=up(wmin_s)
    def tau_lb(t): return lo(iv.log(1+iv.mpf(t)/x)/iv.mpf(up(oneD)))
    def w_lb(tau):
        y=lo(iv.mpf(Dl)*tau/(iv.mpf(ws_hi)**2)); return lo(iv.mpf(ws_lo)*hinv_lo(y))
    # psi(tau)=tau e^{-c0 tau}/w_lb(tau); suffix sup over a tau grid
    taus=[mpf(0)]+[mpf(10)**(-4+6*j/ntau) for j in range(ntau+1)]   # 1e-4 .. 1e2
    cellsup=[]
    for j in range(len(taus)-1):
        ta,tb=taus[j],taus[j+1]
        wl=w_lb(ta) if ta>0 else mpf(0)
        if wl<=0:   # near 0: w >= min(sqrt(Dl tau), ws/2) -> psi <= max(sqrt(tau/Dl), 2tau/ws)
            val=max(up(iv.sqrt(iv.mpf(tb)/Dl)),up(2*iv.mpf(tb)/ws_lo))
        else:
            val=up(iv.mpf(tb)*iv.exp(-c0*ta)/iv.mpf(wl))
        cellsup.append(val)
    tail=up(iv.mpf(taus[-1])*iv.exp(-c0*taus[-1])/iv.mpf(w_lb(taus[-1])))   # tau e^{-c0 tau} decreasing past 1/c0 < 100
    suf=[None]*len(cellsup); m=tail
    for j in range(len(cellsup)-1,-1,-1):
        m=max(m,cellsup[j]); suf[j]=m
    def sup_psi_from(tau):
        # sup over [tau,inf): find cell containing tau
        import bisect
        j=max(0,bisect.bisect_right(taus,tau)-1)
        return suf[min(j,len(suf)-1)]
    # t grid on [0,4], density f(t) = (2-|2-t|)/4
    t1=mpf('1e-6'); ts=[mpf(0),t1]+[mpf(10)**(-6+6.6*j/nt) for j in range(1,nt+1) if mpf(10)**(-6+6.6*j/nt)<4]+[mpf(4)]
    fmax=lambda ta,tb: (min(tb,4-ta) if ta<2<tb else max(min(ta,4-ta),min(tb,4-tb)))/4
    # first cell [0,t1]
    C=iv.sqrt((x+t1)*oneD/Dl); T1=iv.mpf(t1)
    E1=C*T1**1.5/6+T1**2/(4*iv.mpf(ws_lo)); E2=T1**2/8*iv.mpf(suf[0])
    for i in range(1,len(ts)-1):
        ta,tb=ts[i],ts[i+1]; fm=(iv.mpf(fmax(ta,tb)))*(iv.mpf(tb)-iv.mpf(ta))
        tl=tau_lb(ta); wl=w_lb(tl)
        g1=up(1/iv.mpf(wl)) if wl>0 else max(up(1/iv.sqrt(iv.mpf(Dl)*tl)),up(2/iv.mpf(ws_lo)))
        E1+=fm*iv.mpf(g1); E2+=fm*iv.mpf(sup_psi_from(tl))
    an=iv.mpf(1)/10*((1+wmax*wmax)/2*TVV*E1 + Vmax*Psip*((lmax-iv.mpf(1)/2)*E2 + Ll*TVD*E1/c))
    if verbose:
        print('   Dmin %s Dmax %s lmin %s lmax %s Ll %s x %s c %s gam %s E1 %.4f E2 %.4f'%(
            iv.nstr(Dmin,6),iv.nstr(Dmax,6),iv.nstr(lmin,6),iv.nstr(lmax,6),iv.nstr(Ll,5),iv.nstr(x,5),iv.nstr(c,5),iv.nstr(gam,5),float(up(E1)),float(up(E2))))
        print('   anchored pieces: TV(V) %.3e/U, layer %.3e, drift %.3e/U'%(
            float(up(iv.mpf(1)/10*(1+wmax*wmax)/2*2*E1)),float(up(iv.mpf(1)/10*Vmax*Psip*(lmax-0.5)*E2)),float(up(iv.mpf(1)/10*Vmax*Psip*Ll*1.5*E1/c))))
    return float(up(tz)),float(up(an))
if __name__=='__main__':
    rho=0.5
    for f in (0.1,0.2):
        print('rho=%.1f f=%.1f'%(rho,f),flush=True)
        r=run_exact(rho,f,Fr(5,1000))
        print('  Prop I at eps=5e-3: S/psi*=%.5f L/psi*=%.5f'%(r[0],r[1]))
        print('  bounds at U=1e-4:',bounds(rho,r[0],r[1],1e-4,verbose=True),flush=True)
