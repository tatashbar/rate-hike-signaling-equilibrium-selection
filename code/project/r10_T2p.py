# T2(p) across p, by stage kind, at rho=0.5, a=1, f=0.4 (and 0.1); fine grid near the anchored/through-zero switch.
import numpy as np, json, sys
sys.path.insert(0,'.')
from scipy.interpolate import CubicSpline
from r6_dyn import Model
g=json.load(open('r6_gap_results.json'))
for d in g:
    if d['a']!=1.0 or d['rho']!=0.5 or d['frac'] not in (0.1,0.4): continue
    M=Model(d['rho'],d['q'],d['a'],Np=31,Nm=401); Pi=CubicSpline(M.pg,d['Pi']); X=CubicSpline(M.pg,d['X'])
    print('f=',d['frac'],'Pbar',M.Pb)
    for p in np.concatenate([np.linspace(0,0.95,20)])*M.Pb:
        A=M.stage(Pi,X,p,collect='arrays'); mg=M.mg; w=A['dens']*(mg[1]-mg[0])
        Hs=CubicSpline(mg,A['H']); Gs=CubicSpline(mg,A['G']); rs=CubicSpline(mg,A['r'])
        rp=rs.derivative()(mg); om=M.a*(rp-Gs.derivative()(mg))/(rp-Hs.derivative()(mg)); lam=om/(1+om)
        T1=M.beta*np.sum(lam*M.rho*M.cond_exp(Pi.derivative(),p,mg)*w)
        h=1e-4; Pu=(M.stage(Pi,X,p+h)[0]-M.stage(Pi,X,p-h)[0])/(2*h)
        Del=A['Delta']; kind='tz' if Del.min()<0<Del.max() else 'anch'
        m0=mg[np.argmin(abs(Del))]
        print('  p/Pb=%.3f kind=%s m0~%.3f T2=%.2e'%(p/M.Pb,kind,m0,Pu-T1),flush=True)
