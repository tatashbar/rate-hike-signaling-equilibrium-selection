# Round 12: closure search for Proposition I + Proposition T* (interval), rho=0.5. Prints the eps grid.
import sys; sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r12_Tstar_iv import run_exact, bounds
import json
out={}
for f in (0.1,0.15,0.2):
    rows=[]
    for e in (3,4,5,5.5,6,6.2,6.5,7,8,9,10,12):
        eps=Fr(e)/1000; r=run_exact(0.5,f,eps)
        if r is None: rows.append((e,None)); print('f=%.2f eps=%.1fe-3: Prop I fails'%(f,e),flush=True); continue
        tz0,an0=bounds(0.5,r[0],r[1],0.0); tz1,an1=bounds(0.5,r[0],r[1],1e-3)
        # bounds are affine in U: B(U)=B0+U*(B1-B0)/1e-3
        sl=max((tz1-tz0),(an1-an0))/1e-3
        Umax=min((float(eps)-tz0)/((tz1-tz0)/1e-3),(float(eps)-an0)/((an1-an0)/1e-3))
        rows.append((e,float(r[0]),float(r[1]),an0,(an1-an0)/1e-3,Umax))
        print('f=%.2f eps=%.1fe-3: S/psi*=%.4f L/psi*=%.4f anch(0)=%.3e slope %.3f  closes for Ups/psi* <= %.3e'%(f,e,r[0],r[1],an0,(an1-an0)/1e-3,Umax),flush=True)
    out[str(f)]=rows
json.dump(out,open('r12_close_results.json','w'),indent=1)
