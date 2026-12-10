import sympy as sp
C,a,u,D=sp.symbols('C a u D',real=True)
B=D+C; c=u+C; b=1/c
bb=sp.symbols('bb')
T=((B*bb-1)**2+a*(1-C*bb)**2)/(a*(1-C*bb))
tp=sp.diff(T,bb).subs(bb,b)
expr=sp.simplify(sp.together(tp-1))
num,den=sp.fraction(sp.factor(expr))
print("T'-1 numerator:",sp.factor(num)); print("denominator:",sp.factor(den))
# reduce numerator modulo the fixed-point relation (1+a)u^2-(2D+a)u+D^2=0  (solve for a)
asol=sp.solve(sp.Eq((D-u)**2,a*u*(1-u)),a)[0]
red=sp.factor(sp.simplify(num.subs(a,asol)))
print("numerator on equilibrium manifold:",red)
print("denominator on manifold:",sp.factor(sp.simplify(den.subs(a,asol))))
