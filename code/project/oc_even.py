"""Certified lower bound >1 for the even block of DT_N(x*): rebuilds [A_e] exactly as oddcert2.py (same freezing,
same box), then finds by bisection the largest la in (1, lt) at which detcert certifies a sign change of
det(lambda I - A) on (la, lt+0.5) for every A in [A_e].  Usage as oddcert2.py."""
import sys,os,json
HERE=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(HERE,'oddcert2.py')).read().split("sro=float(")[0]
exec(compile(src,'oddcert2','exec'))
sys.path.insert(0,HERE)
from detcert import real_eig_above
Am=0.5*Ae.lo+0.5*Ae.hi; ev=np.linalg.eigvals(Am); lt=float(ev[np.argmax(np.abs(ev))].real)
res=dict(mode=mode,grid='%d/%d'%(M.Np,M.K),rho=rho,f=f,even_float=lt,krawczyk_ok=bool(ok),oddness_certified=oddness_ok)
if lt<=1: res.update(skipped='leading even eigenvalue not above 1')
else:
    lo_,hi_=1.0,lt; best=None
    r=real_eig_above(Ae.lo,Ae.hi,1.0+1e-6,lt+0.5)
    if r['ok']:
        best=r
        for _ in range(30):
            mid=0.5*(lo_+hi_); r=real_eig_above(Ae.lo,Ae.hi,mid,lt+0.5)
            if r['ok']: best=r; lo_=mid
            else: hi_=mid
    res.update(certified=best is not None, lower_bound=best['la'] if best else None, detail=best)
print(json.dumps(res),flush=True)
json.dump(res,open(os.path.join(HERE,'even_%s_%s_%s_%d_%d.json'%(mode,rho,f,M.Np,M.K)),'w'),indent=1)
