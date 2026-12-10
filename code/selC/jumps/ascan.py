# Scan over the weight a: largest (C/D)/Omega on the linear branch of the computed model (rho in {0.5,0.7,0.9}, s=1/2, 400 values of D each). Float.
import numpy as np, sys
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from threshold import T
s,b,ka,sg=0.5,0.99,0.1,1.0
def worst(a):
    m=0
    for rho in (0.5,0.7,0.9):
        DM=1-rho*(1-s)
        for D in np.linspace(s+1e-6,DM,400):
            psi=ka*(D/s-1)/(b*rho); chi=psi*(1-b*rho)/ka; C=s*rho*(chi+sg*psi)
            m=max(m,C/D/T(D,a))
    return m
As=np.logspace(-3,3,241); W=np.array([worst(a) for a in As])
ok=As[W<1]; print('ratio<1 for a in [%.4g, %.4g]'%(ok.min(),ok.max()), 'contiguous:', np.all(np.diff(np.where(W<1)[0])==1))
print('worst at a=1e-3: %.3f ; a=1e3: %.3f'%(W[0],W[-1]))
for a in (0.02,0.05,0.1,10,50,57,60): print(a, round(worst(a),4))
