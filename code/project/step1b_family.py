# Family G(B,C,a): loss (B m - r)^2 + a (z + C m - r)^2, belief m=E[z|r]. Linear r=c z.
import sympy as sp
B,C,a,c,M,z,r=sp.symbols('B C a c M z r',real=True)
L=(B*(r/c)-r)**2+a*(z+C*(r/c)-r)**2
foc=sp.simplify(sp.diff(L,r).subs(r,c*z)*c/(2*z))
print("FOC*c/(2z):",sp.factor(sp.expand(foc)))
q=sp.expand((B-c)**2+a*(C-c)*(1+C-c)); print("quadratic:",sp.collect(q,c))
print("discriminant:",sp.factor(sp.discriminant(q,c)))
Ltop=(B*M-r)**2+a*(M+C*M-r)**2
print("dL/dr at top, belief M:",sp.factor(sp.diff(Ltop,r).subs(r,c*M)))
# numeric scan: classify linear roots
import itertools, random
random.seed(1); bad=0; n=0
for _ in range(20000):
    Bv=random.uniform(0,3); Cv=random.uniform(0,3); av=random.uniform(0.01,5)
    roots=[complex(x) for x in sp.Poly(q.subs({B:Bv,C:Cv,a:av}),c).nroots()]
    for x in roots:
        if abs(x.imag)>1e-12 or x.real<=0: continue
        cv=x.real; n+=1
        backfire = cv<Bv
        survives = (Bv-cv)+av*(1+Cv-cv) <= 1e-12
        if backfire and survives: bad+=1
        if (not backfire) and (survives != (Bv>=Cv-1e-12)): print("conv mismatch",Bv,Cv,av,cv)
print("linear eqs checked:",n," backfire eqs passing top test:",bad)
