# Canonical case: response of inflation per unit of rate in L-, k- - 1, bounds and monotonicity (exact + grid).
import sympy as sp, numpy as np
B,a,k=sp.symbols('B a k',positive=True)
f=B*k**2-(2*B+a)*k+B*(1+a)
print("f(B) =",sp.factor(f.subs(k,B)),"  f(1) =",sp.factor(f.subs(k,1)))
print("df/dB =",sp.factor(sp.diff(f,B)),"  df/da =",sp.factor(sp.diff(f,a)))
km=((2*B+a)-sp.sqrt(a**2+4*a*B*(1-B)))/(2*B)
for Bv in [0.1,0.3,0.5,0.7,0.9,0.99]:
    print(Bv,[round(float(km.subs({B:Bv,a:av}))-1,4) for av in [0.1,0.5,1,2,10]], " lower bound B-1 =",round(Bv-1,3))
print("limit B->0 of k-:",sp.limit(km,B,0,'+')," limit B->1:",sp.simplify(km.subs(B,1)))
