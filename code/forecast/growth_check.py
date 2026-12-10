"""Check of the step-1 forecast signs on the Theorem A3 branch, plus forecast of the CHANGE in the output gap.
Per unit of nu: dE x_t = s-u, dE x_{t+1} = s rho chi, so d E(x_{t+1}-x_t) = u - s + s rho chi (>0 since u>D>=s).
Also checks pi_t falls, E pi_{t+1}, E x_{t+1} rise, chi = psi(1-beta rho)/kappa, bounds (e)."""
import sys, os; _F=os.path.dirname(os.path.abspath(__file__)); _V=os.path.join(_F,'v10_forecasts.py'); sys.path.insert(0,_F); sys.path.insert(0,os.path.dirname(_F))
import importlib.util, random
spec=importlib.util.spec_from_file_location('v10',_V)
src=open(_V).read().split("print('s rho a q")[0]
ns={'__file__':_V}; exec(src,ns); branch=ns['branch']; qM=ns['qM']
from closed_forms import beta,kappa
from mpmath import mpf
random.seed(7); bad=0; n=0; mins=[1e9]*3
for _ in range(400):
    s=random.uniform(.05,.95); rho=random.uniform(.05,.95); a=10**random.uniform(-2,2)
    DM,qm=qM(mpf(s),mpf(rho),mpf(a)); top=min(float(qm),0.99)
    q=random.uniform(1e-3,top)
    r=branch(s,rho,a,q)
    if r is None: continue
    n+=1; u=r['c']-r['C']; g=u-s+s*rho*r['chi']
    ok=(r['dpi']<0 and r['dEpi1']>0 and r['dEx1']>0 and r['dEx0']<0 and g>0 and abs(r['chi']-r['psi']*(1-beta*rho)/kappa)<1e-20)
    bad+= (not ok); mins=[min(mins[0],float(-r['dpi'])),min(mins[1],float(r['dEx1'])),min(mins[2],float(g))]
print('draws',n,'violations',bad,'min -dpi, min dEx1, min growth-forecast rise',mins)
for s,rho,a in [(0.5,0.5,1),(0.8,0.5,1),(0.5,0.8,1)]:
    for q in (0,0.05):
        r=branch(s,rho,a,q); u=r['c']-r['C']
        print(s,rho,a,q,'dE x_t=%+.4f dE x_t+1=%+.4f dE(x_t+1 - x_t)=%+.4f'%(float(r['dEx0']),float(r['dEx1']),float(u-s+s*rho*r['chi'])))
