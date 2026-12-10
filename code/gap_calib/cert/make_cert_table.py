"""Table of the certified points of M'_N (reads kraw_*.json, readoff_*.json, x_*.npy and the grid solutions). Bounds rounded outward."""
import json, math, numpy as np
import os; HERE=os.path.dirname(os.path.abspath(__file__))
P=[(0.8,'1/10','1','1',None,os.path.join(HERE,'..','out','nl_1_2_0.8_0.1_1_1_0.265.json'),'J16_K40_a1_1_kap1o10_rho4o5_sig1'),
   (0.8,'17/100','3/10','63/289',0.255,os.path.join(HERE,'..','out','nl_1_2_0.8_0.17_0.3_0.218_0.265.json'),'J16_K40_a63_289_kap17o100_rho4o5_sig3o10'),
   (0.8,'1/10','1','10/9',0.178,os.path.join(HERE,'..','out','nl_1_2_0.8_0.1_1_1.111_0.265.json'),'J16_K40_a10_9'),
   (0.8,'1/10','1','18',0.102,os.path.join(HERE,'..','out','nl_1_2_0.8_0.1_1_18_0.265.json'),'J16_K40_a18_1'),
   (0.8,'3/125','1/2','3125/591',0.125,os.path.join(HERE,'..','out','nl_1_2_0.8_0.024_0.5_5.288_0.265.json'),'J16_K40_a3125_591_kap3o125_rho4o5_sig1o2'),
   (0.8,'3/1000','1','500/9',0.100,os.path.join(HERE,'..','out','nl_1_2_0.8_0.003_1_55.56_0.265.json'),'J16_K40_a500_9_kap3o1000_rho4o5_sig1'),
   (0.7,'3/125','1','3125/591',0.251,os.path.join(HERE,'..','out','nl_1_2_0.7_0.024_1_5.288_0.265.json'),'J16_K40_a3125_591_kap3o125_rho7o10_sig1'),
   (0.8,'1/10','1','18',0.186,os.path.join(HERE,'..','out','nl_1_4_0.8_0.1_1_18_0.265.json'),'J16_K40_a18_1_kap1o10_n24_rho4o5_sig1'),
   (0.8,'3/125','1','125/18',0.220,os.path.join(HERE,'..','out','nl_1_4_0.8_0.024_1_6.944_0.265.json'),'J16_K40_a125_18_kap3o125_n24_rho4o5_sig1'),
   (0.8,'3/1000','3/10','31000/9',0.180,os.path.join(HERE,'..','out','nl_1_4_0.8_0.003_0.3_3444_0.265.json'),'J16_K40_a31000_9_kap3o1000_n24_rho4o5_sig3o10')]
from fractions import Fraction as F
def dn(x,d): f=10**d; return math.floor(x*f)/f
def up(x,d): f=10**d; return math.ceil(x*f)/f
def sig(x): d=max(3,2-int(math.floor(math.log10(abs(x))))); return d
def rs(r):
    e=int(math.floor(math.log10(r)+1e-9)); m=r/10**e
    return '$10^{%d}$'%e if abs(m-1)<1e-9 else '$%g\\cdot10^{%d}$'%(m,e)
def fd(x): return '$<0.001$' if x<0.001 else '%.2g'%x
rows=[]
for rho,kap,sg,a,qM,f,tag in P:
    k=json.load(open(os.path.join(HERE,'kraw_%s.json')%tag)); r=json.load(open(os.path.join(HERE,'readoff_%s.json')%tag)); x=np.load(os.path.join(HERE,'x_%s.npy')%tag); J=16
    assert k['pass_'] and r['NL_certified']
    g=json.load(open(f)); ps=np.array(g['ps']); pj=np.arange(1,J+1)*(rho/(1-rho))/J
    Pi=np.interp(pj,ps,g['Pi']); X=np.interp(pj,ps,g['X'])
    dP=100*np.abs(x[:J]-Pi).max()/np.abs(Pi).max(); dX=100*np.abs(x[J:]-X).max()/np.abs(X).max()
    d=sig(k['v_lo']); nt=k['kinds'].count('t')
    rows.append('%s & %.1f & %.3g & %.3g & %s & %s & %d & $[%s,%s]$ & %s & $[%.3f,%.3f]$ & %.3f & %s, %s\\\\'%(
        '$\\tfrac15$' if '_n24' in tag else '$\\tfrac13$',rho,float(F(kap)),float(F(sg)),('%.3g'%float(F(a))) if float(F(a))<1000 else '%s'%format(round(float(F(a))),','),rs(k['r']),nt,
        ('%%.%df'%d)%dn(k['v_lo'],d),('%%.%df'%d)%up(k['v_hi'],d),('%%.%df'%d)%dn(k['vband'],d),
        dn(r['Dl_lo'],3),up(r['Dl_hi'],3),dn(r['Gp_lo'],3),fd(dP),fd(dX)))
open(os.path.join(HERE,'cert_rows.tex'),'w').write('\n'.join(rows)+'\n'); print('\n'.join(rows))
