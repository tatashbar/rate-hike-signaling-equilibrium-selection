# Round 9: (i) Phillips-curve identity X = (Pi - beta*Pibar)/kappa at the fixed points; (ii) T1 via omega (no 0/0), T2 = Pi_u' - T1;
# (iii) range of lambda along the stage paths.
import numpy as np, json, sys
sys.path.insert(0,'.')
from scipy.interpolate import CubicSpline
from r6_dyn import Model
g=json.load(open('r6_gap_results.json'))
print("rho a f | max|X-(Pi-b*Pibar)/k| | T1 range | T2 range | max|T2|/T1 | lambda range | lambda* (linear c+)")
for d in g:
    if d['a']!=1.0: continue
    M=Model(d['rho'],d['q'],d['a'],Np=31,Nm=201); Pi=CubicSpline(M.pg,d['Pi']); X=CubicSpline(M.pg,d['X'])
    phil=max(abs(X(p)-(Pi(p)-M.beta*M.uncond(Pi,p))/M.kap) for p in M.pg)
    h=1e-4; T1s=[]; T2s=[]; lams=[]
    for p in np.linspace(-0.9,0.9,19)*M.Pb:
        A=M.stage(Pi,X,p,collect='arrays'); w=A['dens']*(M.mg[1]-M.mg[0])
        Hs=CubicSpline(M.mg,A['H']); Gs=CubicSpline(M.mg,A['G']); rs=CubicSpline(M.mg,A['r'])
        rp=rs.derivative()(M.mg); Hp=Hs.derivative()(M.mg); Gp=Gs.derivative()(M.mg)
        om=M.a*(rp-Gp)/(rp-Hp); lam=om/(1+om)
        dE=M.rho*M.cond_exp(Pi.derivative(),p,M.mg)          # d_p E[Pi(rho theta)|y] exactly
        T1=M.beta*np.sum(lam*dE*w)
        up=M.stage(Pi,X,p+h)[0]; dn=M.stage(Pi,X,p-h)[0]; Pu=(up-dn)/(2*h)
        T1s.append(T1); T2s.append(Pu-T1); inner=np.abs(M.mg)<1.98; lams+= [lam[inner].min(),lam[inner].max()]
    T1s=np.array(T1s); T2s=np.array(T2s)
    D=0.5*(1+M.beta*M.rho*np.mean(np.gradient(d['Pi'],M.pg))/M.kap)  # rough local D for lambda*
    print(d['rho'],d['a'],d['frac'],'| %.1e | [%.4f,%.4f] | [%.2e,%.2e] | %.3f | [%.4f,%.4f]'%(phil,T1s.min(),T1s.max(),T2s.min(),T2s.max(),(np.abs(T2s)/T1s).max(),min(lams),max(lams)),flush=True)
