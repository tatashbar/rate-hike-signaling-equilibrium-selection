# Where the Upsilon and PC_dev numbers of the paper come from.
# (a) certified interval bounds Ups/psi*, PC_dev from read_off on each certified grid (r13_kraw_*.json; 64/160 from read_off_160.json)
# (b) float point values TV(Pi')/psi* at the float centre of each grid (sum |diff of cell slopes|, the same formula as read_off
#     applied to the centre instead of the box)
# (c) the float value of r11_T2bv.py: cubic-spline derivative of the 31-node spline-solver solution r6_gap_results.json,
#     rho=0.5, a=1, f=0.1, sampled at 4001 points
import os,sys,json
here=os.path.dirname(os.path.abspath(__file__)); os.chdir(here); sys.path.insert(0,'.')
import numpy as np
from scipy.interpolate import CubicSpline
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
kap,b,rho=0.1,0.99,0.5; psis=kap/(b*rho)
THR=2.9e-3   # threshold of Claim cor:C, Ups <= 2.9e-3 psi*
print('psi* = %.6f ; threshold of Claim cor:C: Ups/psi* <= %.1e'%(psis,THR))
print('\n(a)+(b) per grid: certified Ups/psi* (read_off on the box), threshold/certified, float Ups/psi* at centre, certified PC_dev')
ro160=None
p160=os.path.join(here,'read_off_160.json')
if os.path.exists(p160):
    ro160=[d for d in json.load(open(p160)) if d.get('ok') and abs(d['r']-1e-10)<1e-20]
for Np,K in ((32,40),(32,80),(48,60),(64,40),(64,80),(64,160)):
    if (Np,K)==(64,160):
        d=ro160[0] if ro160 else None; x=np.load('r17_x_64_160.npy')
    else:
        d=json.load(open('r13_kraw_%d_%d.json'%(Np,K))); x=np.load('r13_x_%d_%d.npy'%(Np,K))
    M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); dp=float(M.dp.mid) if hasattr(M.dp,'mid') else float(M.dp)
    s=np.diff(x[:Np])/dp; Uf=np.abs(np.diff(s)).sum()/psis
    if d:
        print('  %3d/%-3d r=%.0e  cert Ups/psi*=%.4e  thr/cert=%.2f  float Ups/psi*=%.4e  cert PC_dev=%.3e'%(Np,K,d['r'],d['Ups_over_psi'],THR/d['Ups_over_psi'],Uf,d['PC_dev']))
    else:
        print('  %3d/%-3d (no read_off yet)  float Ups/psi*=%.4e'%(Np,K,Uf))
g=json.load(open('r6_gap_results.json'))
d=[x for x in g if x['a']==1.0 and x['rho']==0.5 and abs(x['frac']-0.1)<1e-9][0]
Pi=CubicSpline(d['pg'],d['Pi']); xs=np.linspace(d['pg'][0],d['pg'][-1],4001); dP=Pi.derivative()(xs)
U=np.abs(np.diff(dP)).sum()/psis
print('\n(c) r11_T2bv.py formula on r6_gap_results.json (spline solver, Np=%d): TV(Pi\')/psi* = %.4e, threshold/value = %.1f'%(d['Np'],U,THR/U))
