"""Checks for supplement subsection app:iterselectall, written independently of sym_v6.py.
1. Lemma allG case analysis: random jump data; whenever no v in (w-,w+) has F(v)<U, (E1) or (E2) holds.
2. Lemma alldel, first case: random good types and off-path rates; L > U on Mx(t).
3. notouch elementary inequalities: (A+B)/(d+B) >= A/d for A<d; 1-q >= ln(1/q)/(2 ln 2) on [1/2,1].
4. sympy: jump identity of allnotouch and the alltop identity, re-derived here."""
import numpy as np, sympy as sp
rng=np.random.default_rng(7)
def Phi(z,w,m,D,a): return (D*m-w)**2+a*(z-w)**2
bad=0; tested=0; E1=0; E2=0; found=0
for k in range(200000):
    D=rng.uniform(0.02,0.98); a=rng.uniform(0.05,10); u0=(D+a)/(1+a)
    zh=rng.choice([0.0,rng.uniform(0,1)])
    low_sep=rng.random()<0.5          # every lower limit has belief zh
    mu=zh if low_sep else zh-rng.uniform(1e-3,1)
    wm=rng.uniform(-1.5,1.5)
    U=Phi(zh,wm,mu,D,a)
    flat_above=rng.random()<0.5       # zh is the lower end of a flat (some upper limit belief > zh)
    # upper option: net rate wp>wm, belief mup>=zh, with Phi(zh,wp,mup)=U
    if flat_above:
        mup=zh+rng.uniform(1e-3,1)
    else:
        mup=zh
    # solve (D mup - w)^2 + a(zh-w)^2 = U for w > wm
    A2=1+a; A1=-2*(D*mup+a*zh); A0=(D*mup)**2+a*zh**2-U; disc=A1*A1-4*A2*A0
    if disc<=0: continue
    roots=[(-A1-np.sqrt(disc))/(2*A2),(-A1+np.sqrt(disc))/(2*A2)]
    cands=[w for w in roots if w>wm+1e-9]
    if not cands: continue
    wp=cands[rng.integers(len(cands))]
    tested+=1
    v=np.linspace(wm,wp,4001)[1:-1]
    F=Phi(zh,v,zh,D,a)
    gain=(F<U-1e-12).any()
    e1=(not low_sep) and (not flat_above) and wp<u0*zh
    e2=low_sep and wm>=u0*zh and flat_above
    if gain: found+=1
    else:
        E1+=e1; E2+=e2
        if not (e1 or e2): bad+=1
print('allG: tested',tested,'with gain',found,'no gain:',tested-found,'(E1)',E1,'(E2)',E2,'neither',bad)
# 2. alldel first case
viol=0; n=0
for k in range(200000):
    D=rng.uniform(0.02,0.98); a=rng.uniform(0.05,10); C=rng.uniform(0.01,3)
    t=rng.uniform(0.01,1); mu=t-rng.uniform(0,1)*rng.choice([0,1])
    wl=(D*mu+a*t)/(1+a)+rng.uniform(0,1)          # (Up'): (1+a)wl >= D mu + a t
    wr=wl+rng.uniform(0,1)*rng.choice([0,1])      # w(t+) >= w(t-)
    U=Phi(t,wl,mu,D,a)
    r=wl+C*mu-rng.uniform(1e-4,2)                 # r < w'+C mu
    m=np.linspace(-1.5,1.5,3001); v=r-C*m
    Mx=(v>=wl)&(v<=wr)
    if not Mx.any(): continue
    n+=1
    if (Phi(t,v[Mx],m[Mx],D,a)<=U+1e-12).any(): viol+=1
print('alldel: cases',n,'violations',viol)
# 3. elementary inequalities
q=np.linspace(0.5,1,100001); print('log ineq min', (1-q-np.log(1/q)/(2*np.log(2))).min())
A=rng.uniform(0,1,10**6); d=A+rng.uniform(1e-9,1,10**6); B=rng.uniform(0,5,10**6)
print('ratio ineq min', ((A+B)/(d+B)-A/d).min())
# 4. sympy
D,a,s,x,wm,wp,mm,mp,hi,mph=sp.symbols('D a s x w_m w_p m_m m_p hi m_ph',real=True)
u0=(D+a)/(1+a)
ph=lambda z,w,m:(D*m-w)**2+a*(z-w)**2
beta=(1+a)*((u0*s-wm)+(u0*s-wp))-(D*(s-mm)+D*(s-mp)+2*a*(s-x))
lhs=ph(x,wm,mm)-ph(x,wp,mp)
rhs=(wp-wm)*beta-D*(mp-mm)*((D*mm-wm)+(D*mp-wp))
print('jump identity residual', sp.simplify(sp.expand(lhs-rhs)))
print('alltop identity residual', sp.simplify(sp.expand((ph(hi,wp,hi)-ph(hi,wp,mph))-D*(hi-mph)*(D*(hi+mph)-2*wp))))
