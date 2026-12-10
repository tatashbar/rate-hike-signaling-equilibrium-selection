import sympy as sp
r,s,b,kap,sig=sp.symbols('rho s beta kappa sigma',positive=True)
f=(1-r)**2*(1-s)*(1-b*r)-r*(s*b+sig*kap*(1-s)*(1-r))
g=-(1-s)*(1-r)*(2*(1-b*r)+b*(1-r))-s*b-sig*kap*(1-s)*(1-2*r)
DM=1-r*(1-s); psi=kap*(DM/s-1)/(b*r); G1=psi*((1-r)*(1-b*r)-sig*kap*r)-kap
print('f_prime - stated:',sp.simplify(sp.diff(f,r)-g)); print('f(0), f(1):',f.subs(r,0),sp.simplify(f.subs(r,1)))
print('(s beta rho/kappa) G(1,D_M) - f:',sp.simplify(G1*s*b*r/kap-f))
