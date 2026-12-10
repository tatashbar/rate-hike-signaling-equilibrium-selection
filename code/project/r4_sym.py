import sympy as sp
B,C,a,k,D=sp.symbols('B C a k D',real=True)
N=(B*k-1)+a*((1+C)*k-1); Dn=B*(B*k-1)+a*C*((1+C)*k-1)
cFI=(B+a*(1+C))/(1+a)
print("N=(1+a)(cFI k-1):",sp.simplify(N-(1+a)*(cFI*k-1))==0)
print("Dn(k0) =",sp.factor(sp.simplify(Dn.subs(k,1/cFI)).subs(B,D+C)))
print("B*Phi-1 = aD((1+C)k-1)/Dn:",sp.simplify((B*N/Dn-1)-a*(B-C)*((1+C)*k-1)/Dn)==0)
# Lemma G(a) for a linear branch r=c w as a check of the integral identity
z,y,w,c,m,r=sp.symbols('z y w c m r',real=True)
L=lambda rr,mm,zz:(B*mm-rr)**2+a*(zz+C*mm-rr)**2
U=lambda zz:L(c*zz,zz,zz)
lhs=L(c*y,y,z)-U(z)
# envelope U'(z)=2a((1+C)z-r(z)) needs local IC; check identity L(r(y),y,z)-L(r(y),y,y) - (U(z)-U(y)) with U(z)-U(y)=int U' ; here test the algebraic part
part=sp.expand(L(c*y,y,z)-L(c*y,y,y)-2*a*sp.integrate(w+C*y-c*y,(w,y,z)))
print("mimicry algebra part:",sp.simplify(part)==0)
