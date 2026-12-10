# Exact checks for Part A (q>0). Conjecture E[pi_tau|p_tau]=psi p, E[x_tau|p_tau]=chi p.
import sympy as sp
s,q,b,k,sg,rho,a,psi,chi,p,m,z,i,th,nu,u,D=sp.symbols('s q beta kappa sigma rho a psi chi p m z i theta nu u D',real=True)
EPth=p+s*m                         # Assumption LR
A=1+rho*chi+sg*rho*psi
EPx=rho*chi*EPth+sg*rho*psi*EPth-sg*i+EPth   # E^P x_t
pi=b*rho*psi*EPth+k*EPx
Bh=A+b*rho*psi/k; B=s*Bh; C=s*(A-1)
r=sg*i-A*p
zabs=z+p                            # z = (theta+nu) - p
xgap=(rho*chi+sg*rho*psi)*EPth-sg*i+th + nu
xgap=xgap.subs(th+nu,zabs) if False else (rho*chi+sg*rho*psi)*EPth-sg*i+zabs
e=b*rho*psi*p/k
print("pi/kap = B m + e - r :",sp.simplify(pi/k-(B*m+e-r.subs(i,i)))==0)
print("x+nu = z + C m - r   :",sp.simplify(xgap-(z+C*m-r))==0)
print("D = s(1+beta rho psi/kap):",sp.simplify(B-C-s*(1+b*rho*psi/k))==0)
# shift: z=z'+d, m=m'+d, r=r'+g removes e
d,g=sp.symbols('d g')
sol=sp.solve([B*d+e-g, d+C*d-g],[d,g],dict=True)[0]
print("delta =",sp.simplify(sol[d]-e/(1-(B-C)))==0)
# linear eq r'=c z', c=u+C: E[pi|p] = kap*(B-c)*(-delta)  ; E[x|p] = (1+C-c)*(-delta)
dl=e/(1-D)
psi_u=sp.simplify(k*(D-u)*(-dl)/p); chi_u=sp.simplify((1-u)*(-dl)/p)
print("psi_u:",sp.simplify(psi_u-b*rho*psi*(D-u)/(D-1))==0," chi_u:",sp.simplify(chi_u-(1-u)*b*rho*psi/(k*(D-1)))==0)
# limit at D=1 on the u=1 branch: u'(1)=0
uu=sp.Function('uu')(D)
eq=(1+a)*uu**2-(2*D+a)*uu+D**2
du=sp.solve(sp.diff(eq,D),sp.diff(uu,D))[0].subs(uu,1).subs(D,1)
print("u'(1) on u=1 branch:",sp.simplify(du))
# q* where the conventional branch reaches D=1 (zero response)
ps=k*(1-s)/(s*b*rho)
chiS=q*(1+sg*rho*ps)/(1-q*rho); AS=1+rho*chiS+sg*rho*ps
qs=sp.solve(sp.Eq(ps*(1-b*rho),q*k*AS),q)
print("q* =",[sp.factor(x) for x in qs])
target=(1-s)*(1-b*rho)/(rho*(s*b+(1-s)*(1-b*rho+sg*k)))
print("matches closed form:",[sp.simplify(x-target)==0 for x in qs])
