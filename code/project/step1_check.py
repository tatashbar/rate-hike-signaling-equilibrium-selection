# Step-1 sanity checks for the canonical game: loss L=(B m - r)^2 + a (z - r)^2, separating belief m=Z(r).
import sympy as sp
B,a,k,r,z,M=sp.symbols('B a k r z M',positive=True)
# linear equilibrium r=c z, c=B/k ; fixed point f(k)=0
f=B*k**2-(2*B+a)*k+B*(1+a)
c=B/k
foc=sp.simplify(((B/c-1)**2*r + a*(r-z)).subs(r,c*z))   # must vanish iff f(k)=0
print("FOC/f :",sp.simplify(foc/ f * k**2/(z*B)))
print("f(1)  :",sp.factor(f.subs(k,1)))
disc=sp.expand((2*B+a)**2-4*B*B*(1+a)); print("disc  :",sp.factor(disc))
# exact rational spot checks
for Bv,av in [(sp.Rational(1,2),1),(sp.Rational(9,10),sp.Rational(1,4)),(sp.Rational(6,5),1),(2,1)]:
    roots=sp.solve(f.subs({B:Bv,a:av}),k)
    print("B=",Bv,"a=",av,"roots k:",[sp.nsimplify(x) for x in roots],"numeric",[sp.N(x,8) for x in roots])
# phase line: dk/dlog r = N(k)/(k-1),  N=-(k-1)^2+(a/B)(k-B)
Nk=-(k-1)**2+(a/B)*(k-B)
print("N vs -f/B:",sp.simplify(Nk+f/B))
# top-type deviation in truncated game, belief frozen at M: d/dr of L at r=cM
L=(B*M-r)**2+a*(M-r)**2
d=sp.simplify(sp.diff(L,r).subs(r,B*M/k))
print("dL/dr at top, belief M:",sp.factor(sp.simplify(d.subs(a, B*(k-1)**2/(k-B)))))  # use f(k)=0 to eliminate a
# k_minus -> 1 as B->1 ("do nothing" limit)
km=((2*B+a)-sp.sqrt(a**2+4*a*B*(1-B)))/(2*B)
print("k- at B=1:",sp.simplify(km.subs(B,1)), " dk-/dB at B=1/2,a=1:",sp.N(sp.diff(km,B).subs({B:sp.Rational(1,2),a:1})))
