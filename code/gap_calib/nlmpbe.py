"""Stationary MPBE with non-linear continuation values (Section sec:nonlinear, eq. NLloss) and Theorem N's D1 stage play at
every prior, with i.i.d. floor risk q. Shocks: e = n1 copies, nu = n2 copies of U[-1,1] (Assumption LRb, s = n1/(n1+n2)).
Unknowns: Pi(p) = E[pi | p], X(p) = E[x | p] on the reachable priors |p| <= Pbar = rho n1/(1-rho).
At prior p, with Pt(m) = E[Pi(rho theta) | m], Xt(m) = E[X(rho theta) | m] (theta = p + e, e | z = m):
  G(m) = Xt + sigma Pt,  H(m) = s m + G + (beta/kappa) Pt,  Delta = m + G - H.
D1 play (Thm N): through the singular point (m0, H(m0)) with the c_+ slopes if Delta has an interior zero, else anchored at
(lo, r_FI(lo)) (Delta > 0) or (hi, r_FI(hi)) (Delta < 0). Then Pi_u = kappa E[H - r], X_u = E[G - r];
constrained: X_c = Xbar + sigma Pibar + p, Pi_c = beta Pibar + kappa X_c, with Pibar = E[Pi(rho(p+e))].
Run: python3 -I nlmpbe.py s_n1 s_n2 rho kappa sigma a q [weight_on_new=0.5] [tol=1e-9] > out"""
import sys, json, numpy as np
from scipy.integrate import solve_ivp
sys.dont_write_bytecode=True
n1,n2=int(sys.argv[1]),int(sys.argv[2]); rho,kap,sig,a,q=map(float,sys.argv[3:8]); beta=0.99
WNEW=float(sys.argv[8]) if len(sys.argv)>8 else 0.5; TOL=float(sys.argv[9]) if len(sys.argv)>9 else 1e-9
s=n1/(n1+n2); M=n1+n2; Pbar=rho*n1/(1-rho)
import os
NP,NZ,NE=map(int,os.environ.get('NLGRID','161,601,801').split(','))   # grid sizes (prior, type, shock)
ps=np.linspace(-Pbar,Pbar,NP); zs=np.linspace(-M,M,NZ); es=np.linspace(-n1,n1,NE)
def sumunif_pdf(x,n):            # density of sum of n U[-1,1] (Irwin-Hall shifted)
    from math import comb, factorial
    y=(np.asarray(x)+n)/2.0; out=np.zeros_like(y)
    for k in range(n+1):
        out+= (-1)**k*comb(n,k)*np.clip(y-k,0,None)**(n-1)
    return out/factorial(n-1)/2.0
fe=sumunif_pdf(es,n1) if n1>1 else np.where(np.abs(es)<=1,0.5,0.0)
fnu=lambda x: sumunif_pdf(x,n2) if n2>1 else np.where(np.abs(x)<=1,0.5,0.0)
W=fe[None,:]*fnu(zs[:,None]-es[None,:])
for i in np.where(W.sum(1)<=0)[0]: W[i,np.argmin(np.abs(es-s*zs[i]))]=1.0   # end types: e = s z exactly
W/=W.sum(1,keepdims=True)          # f(e|z) weights
fz=(fe[None,:]*fnu(zs[:,None]-es[None,:])).sum(1); fz/=fz.sum()                 # type density weights
we=fe/fe.sum()
print('LR check: max |E[e|z]-s z| =',np.abs(W@es-s*zs).max())
def u_plus(D,a): return ((2*D+a)+np.sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
def stage(p,Pi,Xf):
    th=rho*(p+es)                                  # next priors
    Pt=W@np.interp(th,ps,Pi); Xt=W@np.interp(th,ps,Xf)
    G=Xt+sig*Pt; H=s*zs+G+(beta/kap)*Pt; Dl=np.gradient(H-G,zs); Gp=np.gradient(G,zs); Hp=np.gradient(H,zs)
    Delta=zs+G-H
    ok=dict(Gp_min=Gp.min(),Dl_min=Dl.min(),Dl_max=Dl.max())
    rFI=(H+a*(zs+G))/(1+a)
    def rhs(z,r):
        Hz=np.interp(z,zs,H);Gz=np.interp(z,zs,G);Hpz=np.interp(z,zs,Hp);Gpz=np.interp(z,zs,Gp)
        P=Hz-r;Q=z+Gz-r; return (P*Hpz+a*Q*Gpz)/(P+a*Q)
    r=np.full(NZ,np.nan)
    sgn=np.sign(Delta); cross=np.where(sgn[:-1]*sgn[1:]<=0)[0]
    if len(cross):
        i=cross[0]; m0=zs[i]-Delta[i]*(zs[i+1]-zs[i])/(Delta[i+1]-Delta[i]); H0=np.interp(m0,zs,H)
        kind='through-zero'
        for side in (+1,-1):
            idx=np.where(zs>m0+1e-9)[0] if side>0 else np.where(zs<m0-1e-9)[0][::-1]
            if len(idx)==0: continue
            j=idx[0]; jc=min(max(j,6),NZ-7); c=Gp[jc]+u_plus(Dl[jc],a); dlt=min(1e-3,abs(zs[j]-m0)/2)   # slope from interior derivatives (end rows of W distort np.gradient)
            zprev=m0+side*dlt; rprev=H0+c*side*dlt
            # the ODE is stiff near the singular point for large a (exponent of the other branch ~ -100), so use an implicit solver
            sol=solve_ivp(lambda z,y: [rhs(z,y[0])],(zprev,zs[idx[-1]]),[rprev],method='Radau',t_eval=zs[idx],rtol=1e-9,atol=1e-11)
            if sol.status==0 and sol.y.shape[1]==len(idx): r[idx]=sol.y[0]
            else: r[idx[:sol.y.shape[1]]]=sol.y[0]
        r[np.abs(zs-m0)<=1e-9]=H0
        r=np.where(np.isnan(r),np.interp(zs,zs[~np.isnan(r)],r[~np.isnan(r)]),r)
    else:
        kind='anchored-lo' if Delta[0]>0 else 'anchored-hi'
        # integrate z as a function of r from the anchor: dz/dr = (P+aQ)/(P H'+a Q G')
        j0=0 if Delta[0]>0 else NZ-1; dr=(1 if Delta[0]>0 else -1)*1e-4
        z,rr=zs[j0],rFI[j0]; path=[(z,rr)]
        def frhs(rr,z):
            Hz=np.interp(z,zs,H);Gz=np.interp(z,zs,G);Hpz=np.interp(z,zs,Hp);Gpz=np.interp(z,zs,Gp)
            P=Hz-rr;Q=z+Gz-rr; return (P+a*Q)/(P*Hpz+a*Q*Gpz)
        zend=zs[-1] if dr>0 else zs[0]
        ev=lambda rr,y: y[0]-zend; ev.terminal=True
        span=10*(np.abs(rFI).max()+np.abs(H).max()+1)
        sol=solve_ivp(lambda rr,y:[frhs(rr,y[0])],(rr+dr,rr+np.sign(dr)*span),[z],method='Radau',events=ev,dense_output=True,rtol=1e-9,atol=1e-11)
        rend=sol.t[-1]; rg=np.linspace(rr+dr,rend,20001); zg=sol.sol(rg)[0]
        path=[(z,rr)]+list(zip(zg,rg))
        pz,pr=np.array(path).T
        o=np.argsort(pz); r=np.interp(zs,pz[o],pr[o])
    Piu=kap*np.sum(fz*(H-r)); Xu=np.sum(fz*(G-r))
    back=np.sum(fz[1:-1]*(np.gradient(r,zs)[1:-1]<=Hp[1:-1]))   # mass of types whose shock backfires (r' <= H')
    return Piu,Xu,kind,ok,back,r,H,G
# initial guess: linear fixed point of the Gaussian branch
from numpy import sqrt
def Gfun(D):
    u=u_plus(D,a); psi=kap*(D/s-1)/(beta*rho); R=(D-u)/(D-1); X=(1-u)*beta*rho*psi/(kap*(D-1))
    return psi*(1-q*rho)-((1-q*rho)*(q*kap*(1+sig*rho*psi)+q*beta*rho*psi+(1-q)*beta*rho*psi*R)+q*kap*rho*(q*(1+sig*rho*psi)+(1-q)*X))
Ds=np.linspace(s+1e-6,1-1e-6,20000); g=np.array([Gfun(D) for D in Ds]); k=np.where(g[:-1]*g[1:]<=0)[0]
D0=Ds[k[0]]; psi0=kap*(D0/s-1)/(beta*rho); chi0=psi0*(1-beta*rho)/kap; DM=1-rho*(1-s)
print('linear zero D=%.4f D_M=%.4f psi=%.4f chi=%.4f'%(D0,DM,psi0,chi0))
Pi=psi0*ps; Xf=chi0*ps
for it in range(400):
    Piu=np.zeros(NP);Xu=np.zeros(NP);kinds=[];oks=[];backs=[]
    kinds=[None]*NP
    for i in range(NP//2,NP):                      # model is symmetric: Pi, X odd in p
        a1,a2,kd,ok,bk,*_=stage(ps[i],Pi,Xf); Piu[i]=a1;Xu[i]=a2;kinds[i]=kd;oks.append(ok);backs.append(bk)
        Piu[NP-1-i]=-a1;Xu[NP-1-i]=-a2;kinds[NP-1-i]={'anchored-hi':'anchored-lo','anchored-lo':'anchored-hi'}.get(kd,kd)
    Pib=np.array([we@np.interp(rho*(p+es),ps,Pi) for p in ps]); Xb=np.array([we@np.interp(rho*(p+es),ps,Xf) for p in ps])
    Xc=Xb+sig*Pib+ps; Pic=beta*Pib+kap*Xc
    Pin=(1-q)*Piu+q*Pic; Xn=(1-q)*Xu+q*Xc
    err=max(np.abs(Pin-Pi).max(),np.abs(Xn-Xf).max())
    Pi=(1-WNEW)*Pi+WNEW*Pin; Xf=(1-WNEW)*Xf+WNEW*Xn; Pi=(Pi-Pi[::-1])/2; Xf=(Xf-Xf[::-1])/2
    if it%5==0 or err<TOL: print('it',it,'err %.2e'%err,'kinds',{k:kinds.count(k) for k in set(kinds)},flush=True)
    if err<TOL: break
nonlin=np.abs(Pi-np.polyfit(ps,Pi,1)[0]*ps).max()
res=dict(params=dict(n1=n1,n2=n2,s=s,rho=rho,kappa=kap,sigma=sig,a=a,q=q),err=err,iters=it,
 linear_zero_D=D0,DM=DM,ps=ps.tolist(),Pi=Pi.tolist(),X=Xf.tolist(),kinds=kinds,
 Gp_min=min(o['Gp_min'] for o in oks),Dl_min=min(o['Dl_min'] for o in oks),Dl_max=max(o['Dl_max'] for o in oks),
 backfire_mass_max=max(backs),slope_Pi_center=float(np.gradient(Pi,ps)[NP//2]),psi_linear=psi0,
 max_dev_from_linear_fit=float(nonlin))
json.dump(res,open('nl_%d_%d_%g_%g_%g_%.4g_%g%s.json'%(n1,n2,rho,kap,sig,a,q,'' if NP==161 else '_grid%d'%NP),'w'))
print({k:v for k,v in res.items() if k not in ('ps','Pi','X','kinds')})
print('kinds by p:',{k:kinds.count(k) for k in set(kinds)}, '| anchored priors:',[round(p,2) for p,k in zip(ps,kinds) if k!='through-zero'][:6],'...')
