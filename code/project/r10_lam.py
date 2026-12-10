# Round 10: check the lambda ODE  Delta*lambda' = Phi(lambda,D),  Phi = aD(1-l)/((1+a)l-a) - l(1-D),
# and the maximum-principle range lambda in [lambda*(Dmin), lambda*(Dmax)] along each stage path.
import numpy as np, json, sys
sys.path.insert(0,'.')
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from r6_dyn import Model
g=json.load(open('r6_gap_results.json'))
def Phi(l,D,a): return a*D*(1-l)/((1+a)*l-a)-l*(1-D)
def lstar(D,a): return brentq(lambda l:Phi(l,D,a),a/(1+a)+1e-12,1-1e-12)
for d in g:
    if d['a']!=1.0 or d['rho']!=0.5: continue
    M=Model(d['rho'],d['q'],d['a'],Np=31,Nm=201); Pi=CubicSpline(M.pg,d['Pi']); X=CubicSpline(M.pg,d['X'])
    worst=[]; kinds=set()
    for p in np.linspace(-0.95,0.95,9)*M.Pb:
        A=M.stage(Pi,X,p,collect='arrays'); mg=M.mg
        Hs=CubicSpline(mg,A['H']); Gs=CubicSpline(mg,A['G']); rs=CubicSpline(mg,A['r'])
        rp=rs.derivative()(mg); Hp=Hs.derivative()(mg); Gp=Gs.derivative()(mg); D=Hp-Gp
        om=M.a*(rp-Gp)/(rp-Hp); lam=om/(1+om); Del=A['Delta']
        inner=np.abs(mg)<1.9
        lp=np.gradient(lam,mg); res=(Del*lp-Phi(lam,D,M.a))[inner]
        Dmin,Dmax=D[inner].min(),D[inner].max()
        worst.append((p,Dmin,Dmax,lam[inner].min(),lam[inner].max(),lstar(Dmin,1.0),lstar(Dmax,1.0),abs(res).max(),Del.min()<0<Del.max()))
    print('f=',d['frac'])
    for w in worst: print('  p=%.3f D[%.3f,%.3f] lam[%.4f,%.4f] lam*[%.4f,%.4f] ODE res %.1e zero-inside %s'%w)
