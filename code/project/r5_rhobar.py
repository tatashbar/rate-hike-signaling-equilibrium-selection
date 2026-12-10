# For which rho is the bounded-shock theorem A3 valid for every q<1 (q_M>=1, gap empty)?
import numpy as np
from scipy.optimize import brentq
from r3_qM import qM
b,k,sg=0.99,0.1,1.0
for s in [0.3,0.5,0.8,0.95]:
    row=[]
    for a in [1.0,10.0]:
        f=lambda rho: min(qM(s,b,k,sg,rho,a)[0],5.0)-1.0
        grid=np.linspace(0.01,0.99,99); v=[f(x) for x in grid]
        idx=[i for i in range(len(grid)-1) if v[i]>0 and v[i+1]<=0]
        rb=brentq(f,grid[idx[0]],grid[idx[0]+1]) if idx else (0.99 if v[-1]>0 else 0.0)
        row.append(f"a={a}: rho_bar={rb:.3f}")
    print(f"s={s}: "+"; ".join(row))
