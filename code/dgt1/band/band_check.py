"""Checks for Proposition prop:Dgt1robust (D > 1: backfire on a band).
1. sympy: n(1) = (D-1)^2, n(u0) = aD(D-1)/(1+a), disc n = a(a-4D(D-1)), vertex of n = 1 + (2(D-1)-a)/(2(1+a)),
   and r' - B = -aD(1-u)/e(u) on local IC at m = z (as in Lemma uODE).
2. mpmath: the closed form of zeta(1) against exp(-int_1^{u0} e/n du) at random (D, a), both cases.
3. random test of the jump lemma: type z indifferent between (r0, m0) and (r1, z), m0 < z, r0 < r1,
   r1 < r_FI(z) and r1 <= (1+C) z  ==>  inflation rises across the jump; and the same draws without r1 <= (1+C) z.
Run: python3 -I band_check.py"""
import random
import sympy as sp
from mpmath import mp, mpf, quad, exp, sqrt, atan, log
B,C,a,z,r,m,u,D_=sp.symbols('B C a z r m u D',real=True)
D=B-C
L=(B*m-r)**2+a*(z+C*m-r)**2
rp=(-sp.diff(L,m)/sp.diff(L,r)).subs(m,z).subs(r,(C+u)*z)
e=lambda D,a,u:(D+a)-(1+a)*u
n=lambda D,a,u:(1+a)*u**2-(2*D+a)*u+D**2
assert sp.simplify(rp-B-(-a*D*(1-u)/e(D,a,u)))==0
u0=(D_+a)/(1+a)
assert sp.simplify(n(D_,a,1)-(D_-1)**2)==0
assert sp.simplify(n(D_,a,u0)-a*D_*(D_-1)/(1+a))==0
assert sp.simplify(sp.discriminant(n(D_,a,u),u)-a*(a-4*D_*(D_-1)))==0
assert sp.simplify((2*D_+a)/(2*(1+a))-(1+(2*(D_-1)-a)/(2*(1+a))))==0
print('sympy identities: ok')
mp.dps=30
def z1_int(D,a): return exp(-quad(lambda x:e(D,a,x)/n(D,a,x),[1,(D+a)/(1+a)]))
def z1_cf(D,a):
    pre=sqrt(a*D/((1+a)*(D-1)))
    if a<4*D*(D-1):
        mu=sqrt(a*(4*D*(D-1)-a)); E=a/mu*(atan(a/mu)+atan((2*(D-1)-a)/mu))
    else:
        nu=sqrt(a*(a-4*D*(D-1))); E=a/(2*nu)*log(abs((a-nu)*(a-2*(D-1)+nu)/((a+nu)*(a-2*(D-1)-nu))))
    return pre*exp(-E)
random.seed(0); worst=0; lo,hi=1,0; ncx=0
for _ in range(2000):
    Dv=mpf(1+10**random.uniform(-2,0.7)); av=mpf(10**random.uniform(-2,2))
    if abs(av-4*Dv*(Dv-1))<1e-6: continue
    ncx+=av<4*Dv*(Dv-1)
    x,y=z1_int(Dv,av),z1_cf(Dv,av); worst=max(worst,abs(x/y-1)); lo=min(lo,x); hi=max(hi,x)
print('closed form of zeta(1): 2000 draws (%d complex case), max rel. error %.1e, range [%.3f, %.3f]'%(ncx,float(worst),float(lo),float(hi)))
import numpy as np
rng=np.random.default_rng(1)
for keep in (True,False):
    bad=tot=0
    for _ in range(200000):
        Dv=rng.uniform(1.001,5); Cv=rng.uniform(0,2); Bv=Dv+Cv; av=np.exp(rng.uniform(-4,4)); s=1+Cv; cfi=(Bv+av*s)/(1+av)
        zv=rng.uniform(0.01,1)
        r1=zv*(rng.uniform(-3,min(s,cfi)) if keep else rng.uniform(s,cfi) if cfi>s else rng.uniform(-3,min(s,cfi)))
        if not keep and not (s*zv<r1<cfi*zv): continue
        m0=zv-rng.uniform(1e-4,3)
        U=(Bv*zv-r1)**2+av*(s*zv-r1)**2
        A2=1+av; A1=-2*(Bv*m0+av*(zv+Cv*m0)); A0=(Bv*m0)**2+av*(zv+Cv*m0)**2-U; d=A1*A1-4*A2*A0
        if d<0: continue
        for r0 in ((-A1-np.sqrt(d))/(2*A2),(-A1+np.sqrt(d))/(2*A2)):
            if r0>=r1: continue
            tot+=1; bad+=((Bv*zv-r1)-(Bv*m0-r0))<=0
    print('jump lemma, %s r1 <= (1+C)z: %d cases, %d where inflation does not rise'%('with' if keep else 'with (1+C)z < r1 < r_FI(z) in place of',tot,bad))
