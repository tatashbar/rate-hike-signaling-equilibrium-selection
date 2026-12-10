# Round 1, Part A: closed form of the stage game from the Calvo model with publication lag 1 and
# i.i.d. one-period constrained states (prob q, rate stuck at 0 deviation).
import sympy as sp
q,b,rho,sig,kap,s,lam,mu,i,theta,nu,p=sp.symbols('q beta rho sigma kappa s lambda mu i theta nu p',real=True)
chi,psi=sp.symbols('chi psi')
# X(mu)=chi*mu, Pi(mu)=psi*mu: expected output/inflation of a future period whose state is unknown,
# given public mean mu of that period's theta. Unconstrained future periods contribute 0 (offset of known part).
Acon=1+rho*chi+sig*rho*psi                 # constrained period: x_c = mu*(1+rho chi + sigma rho psi)
sol=sp.solve([sp.Eq(chi,q*Acon), sp.Eq(psi,q*(kap*Acon+b*rho*psi))],[chi,psi],dict=True)[0]
A=sp.simplify(1+rho*sol[chi]+sig*rho*sol[psi])
print("chi =",sp.factor(sol[chi])); print("psi =",sp.factor(sol[psi])); print("A =",sp.factor(A))
Aclaim=(1-q*b*rho)/((1-q*rho)*(1-q*b*rho)-q*rho*sig*kap)
print("A matches claim:",sp.simplify(A-Aclaim)==0)
# current unconstrained period: public belief m of theta, i rate.
m=sp.symbols('m')
Ex1=sol[chi]*rho*m; Epi1=sol[psi]*rho*m
EPx=Ex1-sig*(i-Epi1)+m            # public expectation of x_t
pi=b*Epi1+kap*EPx
x=Ex1-sig*(i-Epi1)+theta          # actual output (households spend theta)
Bhat=sp.simplify(sp.diff(pi,m)/kap); print("Bhat = A/(1-q beta rho):",sp.simplify(Bhat-A/(1-q*b*rho))==0)
print("pi = kappa*(Bhat*m - sigma*i):",sp.simplify(pi-kap*(Bhat*m-sig*i))==0)
print("x+nu = (theta+nu) + (A-1)*m - sigma*i:",sp.simplify(x+nu-((theta+nu)+(A-1)*m-sig*i))==0)
Bc=s*A/(1-q*b*rho); Cc=s*(A-1); D=sp.simplify(Bc-Cc)
print("D = B - C =",sp.factor(D)); print("D - s*(1+q b rho A/(1-q b rho)) =",sp.simplify(D-s*(1+q*b*rho*A/(1-q*b*rho))))
# numbers: canonical and constrained
vals={b:sp.Rational(99,100),kap:sp.Rational(1,10),sig:1,rho:sp.Rational(8,10),s:sp.Rational(1,2)}
for qq in [0,sp.Rational(1,20),sp.Rational(1,10),sp.Rational(1,5)]:
    v=dict(vals); v[q]=qq
    den=((1-q*rho)*(1-q*b*rho)-q*rho*sig*kap).subs(v)
    print("q=",qq,"det-denominator>0:",den>0," A=",sp.N(A.subs(v),6)," B=",sp.N(Bc.subs(v),6)," C=",sp.N(Cc.subs(v),6)," D=",sp.N(D.subs(v),6))
# q* solving D=1 at these parameters
qs=sp.nsolve((D-1).subs(vals),q,0.3); print("q* (D=1) at beta=.99,kappa=.1,sigma=1,rho=.8,s=.5:",qs)
