import numpy as np
def phi(y,a):
    S=np.sqrt(a*a+4*a*y*(1-y)); return 2*y/(2*y+a+S)
def qD(D,s,rho,a,beta,gam):
    x=beta*rho; W=1-x+x*phi(1-D,a); K1=(1-rho)*(1-x)-gam*rho
    N=x*s/(D-s)-K1; return W/(W+N)
def scan(beta,gam,ns=60,nr=60,na=19,nD=3000,smin=0.002):
    nonmono=0; nonuniq=0; ex=[]
    for rho in np.linspace(0.01,0.995,nr):
      for s in np.concatenate([np.geomspace(smin,0.05,10),np.linspace(0.05,0.995,ns)]):
        DM=1-rho*(1-s); Ds=s+(DM-s)*np.linspace(0,1,nD)[1:]**1.0
        # also refine near s
        Ds=np.unique(np.concatenate([Ds, s+(DM-s)*np.geomspace(1e-8,1e-3,200)]))
        for a in 10**np.linspace(-3,3,na):
          qs=qD(Ds,s,rho,a,beta,gam); qM=qs[-1]; cap=min(qM,1.0)
          m=(qs<1)
          if np.any(np.diff(qs)[m[:-1]&m[1:]]<=0): nonmono+=1
          run=np.maximum.accumulate(qs)
          bad=(qs<run-1e-14)&(qs<cap)
          if np.any(bad):
              nonuniq+=1
              if len(ex)<3: ex.append((rho,s,a,float(qs[bad].min()),cap))
    return nonmono,nonuniq,ex
for beta in [0.99,0.9,0.5]:
  for gam in [0.1,0.5,1,3,10]:
    print(beta,gam,scan(beta,gam),flush=True)
