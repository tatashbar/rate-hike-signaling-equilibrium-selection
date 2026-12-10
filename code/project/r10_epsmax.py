# Round 10: largest |T2| allowance eps_max(q) for which Proposition I (with the proved lambda range of Proposition Lambda) gives D3.
# Also covers q below q_M (the continuation from q=0).
from fractions import Fraction as Fr
import sys; sys.path.insert(0,'.')
from r10_cone import run
from r2_qcurve import qstar
from r3_qM import qM
def ok(rho,f,eps):
    r=run(rho,f,eps); return r is not None and r[0] is True
for rho in (0.5,0.7):
    qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,1.0)[0]
    print('rho',rho,'q_M=%.4f q*=%.4f'%(qm,qs))
    for f in (-qm/(qs-qm)*x for x in (0.99,0.75,0.5,0.25)) if False else []: pass
    fs=[-qm/(qs-qm)*x for x in (0.999,0.9,0.75,0.5,0.25)]+[0.0,0.1,0.2,0.3,0.4]
    for f in fs:
        q=qm+f*(qs-qm)
        lo,hi=Fr(0),Fr(1,10)
        if not ok(rho,f,lo): print('  q=%.4f f=%+.3f  fails even with T2=0'%(q,f)); continue
        for _ in range(30):
            mid=(lo+hi)/2
            if ok(rho,f,mid): lo=mid
            else: hi=mid
        print('  q=%.4f f=%+.3f  eps_max=%.3e'%(q,f,float(lo)),flush=True)
