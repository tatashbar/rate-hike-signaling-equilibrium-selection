"""Remark NS at q>0: on a backfiring linear branch (root u_-), current inflation rises iff u<D but the
current-period output forecast rises iff u<s. Search for a linear-stage fixed point with u_-, 0<q<1, s<u_-<D (Gaussian sense)."""
from mpmath import mp, mpf, sqrt, findroot
mp.dps=30
be,ka,si=mpf('0.99'),mpf('0.1'),mpf(1)
def um(D,a): return ((2*D+a)-sqrt(a*(a+4*D*(1-D))))/(2*(1+a))
found=0
for s in ['0.3','0.5','0.7']:
  for rho in ['0.3','0.5','0.8']:
    for a in ['0.001','0.01','0.1']:
      for q in ['0.02','0.1','0.3']:
        s_,r_,a_,q_=map(mpf,(s,rho,a,q))
        psi=lambda D: ka*(D/s_-1)/(be*r_)
        f=lambda D:(1-q_)*psi(D)*(1-be*r_*(D-um(D,a_))/(D-1))+q_*(psi(D)*((1-r_)*(1-be*r_)-si*ka*r_)-ka)
        xs=[s_+(1-s_)*k/800 for k in range(1,800)]; vs=[f(x) for x in xs]
        for k in range(798):
            if vs[k]*vs[k+1]<=0:
                D=findroot(f,(xs[k],xs[k+1]),solver='bisect'); u=um(D,a_)
                if s_<u<D:
                    found+=1
                    if found<=3: print('s',s,'rho',rho,'a',a,'q',q,'D=%s u_-=%s  dpi/ka=D-u=%s  dEx_t=s-u=%s'%tuple(mp.nstr(x,6) for x in (D,u,D-u,s_-u)))
print('examples with backfire on inflation but falling current output forecast:',found)
