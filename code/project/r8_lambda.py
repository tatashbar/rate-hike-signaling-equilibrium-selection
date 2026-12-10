# Sign of the lambda-sensitivity term E[d_p lambda * Delta] at computed fixed points (Proposition P reduction).
import numpy as np, json, sys
sys.path.insert(0,'.')
from scipy.interpolate import CubicSpline
from r6_dyn import Model
g=json.load(open('r6_gap_results.json'))
print("rho a f | min/max over p of  T2=-kap*E[d_p lam*Delta]  and T1=beta*E[lam*d_p E[Pi|y]] | Pi_u'")
for d in g:
    if d['a']!=1.0 or d['frac'] not in (0.1,0.7,0.95): continue
    M=Model(d['rho'],d['q'],d['a'],Np=31,Nm=201); Pi=CubicSpline(M.pg,d['Pi']); X=CubicSpline(M.pg,d['X'])
    h=1e-4; T2s=[]; T1s=[]; Pus=[]
    for p in M.pg[3:-3:3]:
        A=M.stage(Pi,X,p,collect='arrays'); Bq=M.stage(Pi,X,p+h,collect='arrays'); Cm=M.stage(Pi,X,p-h,collect='arrays')
        dm=M.mg[1]-M.mg[0]; w=A['dens']*dm; inner=np.abs(A['Delta'])>1e-3
        lam=lambda S: -(S['H']-S['r'])/S['Delta']
        dlam=(lam(Bq)-lam(Cm))/(2*h)
        T2=-M.kap*np.sum((dlam*A['Delta']*w)[inner])
        dE=((Bq['H']-Bq['G']-M.mg/2)-(Cm['H']-Cm['G']-M.mg/2))/(2*h)*M.kap/M.beta  # d_p E[Pi|y]
        T1=M.beta*np.sum((lam(A)*dE*w)[inner])
        Pu=M.kap*(np.sum((Bq['H']-Bq['r'])*w)-np.sum((Cm['H']-Cm['r'])*w))/(2*h)
        T2s.append(T2); T1s.append(T1); Pus.append(Pu)
    print(d['rho'],d['a'],d['frac'],'| T2 [%.4g, %.4g]  T1 [%.4g, %.4g] | Pu\' [%.4g, %.4g]  T1+T2-Pu\' max %.1e'%(min(T2s),max(T2s),min(T1s),max(T1s),min(Pus),max(Pus),max(abs(np.array(T1s)+np.array(T2s)-np.array(Pus))) ),flush=True)
