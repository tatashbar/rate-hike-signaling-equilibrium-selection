# Slope bounds on Pi and X+sigma*Pi at the computed fixed points (Corollary D3 check).
import json, sys, numpy as np
from scipy.interpolate import CubicSpline
f=sys.argv[1] if len(sys.argv)>1 else 'r6_gap_results.json'
b,k,sg=0.99,0.1,1.0
print("rho a frac q | supPi'/psi* infPi'*(b rho/k) min(X+sPi)' | Dmax Gp' slack")
for d in json.load(open(f)):
    if 'error' in d: print(d); continue
    pg=np.array(d['pg']); P=CubicSpline(pg,d['Pi']); Y=CubicSpline(pg,np.array(d['X'])+sg*np.array(d['Pi']))
    # the conditional expectation integrates Pi over rho(p+e), e in [-1,1]; check slopes on the reachable range
    x=np.linspace(pg[0],pg[-1],4001); P1=P.derivative()(x); Y1=Y.derivative()(x)
    psis=k*(1-0.5)/(0.5*b*d['rho'])
    print(d['rho'],d['a'],d['frac'],round(d['q'],4),'| %.4f %.4f %.4f | %.4f %.4f %.4f'%(P1.max()/psis,P1.min()*b*d['rho']/k,Y1.min(),d['Dmax'],d['Gpmin'],d['slack']))
