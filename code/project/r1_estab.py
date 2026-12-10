# E-stability of linear equilibria of G(B,C,a): perceived belief slope b (m=b r), best response c(b), T(b)=1/c(b).
import sympy as sp, random
B,C,a,bb=sp.symbols('B C a b',real=True)
T=((B*bb-1)**2+a*(1-C*bb)**2)/(a*(1-C*bb))
Tp=sp.diff(T,bb)
# fixed points b=1/c with u=c-C in [0,1] root of (1+a)u^2-(2D+a)u+D^2=0
random.seed(7); bad=0; n=0; stats={'conv_stable':0,'conv_unstable':0,'bf_stable':0,'bf_unstable':0}
for _ in range(20000):
    Bv=random.uniform(0,3); Cv=random.uniform(0,3); av=10**random.uniform(-2,2); D=Bv-Cv
    disc=av*(av+4*D*(1-D))
    if disc<0: continue
    for sgn in (1,-1):
        u=((2*D+av)+sgn*disc**0.5)/(2*(1+av)); c=u+Cv
        if c<=0: continue
        b=1/c
        if abs(1-Cv*b)<1e-9: continue
        tp=float(Tp.subs({B:Bv,C:Cv,a:av,bb:b})); n+=1
        conv = c>Bv
        key=('conv' if conv else 'bf')+('_stable' if tp<1 else '_unstable'); stats[key]+=1
print(n,stats)
# exact closed form of T'(b*) - 1 at a fixed point, C=0
B0,a0,k=sp.symbols('B0 a0 k',positive=True)
T0=((B0*bb-1)**2+a0)/a0; tp0=sp.diff(T0,bb).subs(bb,k/B0)   # b=1/c=k/B
print("C=0: T'(b*) = 2B(k-1)/a ->", sp.simplify(tp0), " ; T'<1 iff 2B(k-1)<a")
