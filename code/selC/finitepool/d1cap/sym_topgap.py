import sympy as sp
D,a,C,x1,x2,r,m,z,y,v,w=sp.symbols('D a C x1 x2 r m z y v w',positive=True)
B=D+C
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
S=sp.sqrt(a*(a+4*D*(1-D))); up=((2*D+a)+S)/(2*(1+a)); um=((2*D+a)-S)/(2*(1+a)); u0=(D+a)/(1+a)
n=lambda u:(1+a)*u**2-(2*D+a)*u+D**2
print('up root',sp.simplify(sp.expand(n(up))))
cp=up+C
# pool rate: z1 indifferent between c_+ z1 (belief z1) and (r, belief 1)
L0=L(cp*x1,x1,x1)
quad=sp.expand(L(r,1,x1)-L0)   # =0
A_=quad.coeff(r,2); B_=quad.coeff(r,1); C_=quad.coeff(r,0)
disc4=sp.expand(B_**2/4-A_*C_)
K=a*(1-up); q=((1+a)*K-a)*x1**2+2*a*D*x1-a*D**2
print('disc/4 - q',sp.simplify(sp.expand(disc4-q)))
print('A_',A_,' root center',sp.simplify(-B_/(2*A_)))
# L(r,m,t) in net-rate form
print('net form',sp.simplify(sp.expand(L(r,m,z)-((D*m-(r-C*m))**2+a*(z-(r-C*m))**2))))
# separated at x2: L(w+C x2, x2, x2)
F=lambda w,z:(D*z-w)**2+a*(z-w)**2
print('F min decomposition',sp.simplify(sp.expand(F(w,x2)-((1+a)*(w-u0*x2)**2+a*(1-D)**2*x2**2/(1+a)))))
# delta_b two forms
s=sp.symbols('s',positive=True); vb=u0+s/x2
f=lambda v:D*(D-v)/((D+a)-(1+a)*v)
print('delta_b form',sp.simplify(D-f(vb)-(D/(1+a))*(a-(u0-D)*x2/s)))
# g expansion
rp,wp=sp.symbols('r_p w_p'); beta=a*(1-(1-D)**2/(1+a))
g=beta*(x2-a*wp/beta)**2+a*wp**2-a**2*wp**2/beta+(B-rp)**2
print('g',sp.simplify(sp.expand(g-((B-rp)**2+a*(x2-wp)**2-a*(1-D)**2*x2**2/(1+a)))))
# P+aQ at start: P=D x2 - w_b, Q = x2 - w_b
print('P+aQ',sp.simplify(sp.expand((D*x2-(u0*x2+s))+a*(x2-(u0*x2+s))+(1+a)*s)))
# t*: delta_b<=T iff s<=t* x2
T=sp.symbols('T',positive=True)
ts=(u0-D)/(a-(1+a)*T/D)
print('t* boundary',sp.simplify(((D/(1+a))*(a-(u0-D)/ts))-T))
# z1 maximizer and tilde r
mstar=(r-wp)/C
mx=((B+a*C)*r-a*C*x1)/(B**2+a*C**2)
print('mx<=m* equiv', sp.simplify(sp.expand((mstar-mx)*C*(B**2+a*C**2)-(B*D*r-((B**2+a*C**2)*wp-a*C**2*x1)))))
print('argmin L in m',sp.simplify(sp.solve(sp.diff(L(r,m,x1),m),m)[0]-mx))
# hat r
U_=sp.symbols('U_'); cpU=U_+C
print('hat r', sp.simplify((D*r/(2*C*(U_-D)+D*cpU)).subs(r, x1*(cpU+2*C*(U_-D)/D)) - x1))
# ratio 8.3%
Dv=sp.Rational(17,24); Cv=sp.Rational(55,432); Bv=Dv+Cv
for d in [0.0639,0.0638,0.0189]: print(d, d/(float(Bv)-d))
print('B',Bv,float(Bv),'C/B',Cv/Bv)
