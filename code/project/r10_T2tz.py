# Round 10, Proposition T (through-zero paths): explicit bound
#   |T2(p)| <= beta*rho*(S-L)*PhiD_max*[ I1(m0) + (S/psi*) I2(m0)/c_min ]
# I1 = int Tail(t)/(2-|t|) dt,  I2 = int Tail(t)/(2-max_{[m0,t]}|t'|) dt, Tail(t)=P(type beyond t, away from m0).
import numpy as np, sys
from fractions import Fraction as Fr
sys.path.insert(0,'.')
from scipy.integrate import quad
from r10_cone import run, lstar_up, Phi
from scipy.optimize import brentq
def lstar(D): return brentq(lambda l: float(Phi(Fr(l),Fr(D))) if False else (D*(1-l)/(2*l-1)-l*(1-D)),0.5+1e-14,1-1e-14)
def Pgt(t): return (2-t)**2/8 if t>=0 else 1-(2+t)**2/8
def Plt(t): return 1-Pgt(t)
def I12(m0):
    tail=lambda t: Pgt(t) if t>m0 else Plt(t)
    I1=quad(lambda t: tail(t)/(2-abs(t)),-2,m0,limit=200)[0]+quad(lambda t: tail(t)/(2-abs(t)),m0,2,limit=200)[0]
    def w(t):
        lo,hi=min(m0,t),max(m0,t); M=max(abs(lo),abs(hi)) if lo*hi>0 else max(abs(lo),abs(hi))
        return tail(t)/(2-M)
    I2=quad(w,-2,m0,limit=200)[0]+quad(w,m0,2,limit=200)[0]
    return I1,I2
def bound(rho,S_psi,L_psi,m0):
    psis=0.1/(0.99*rho); S,L=S_psi*psis,L_psi*psis
    Dmin,Dmax=0.5+L_psi/2,0.5+S_psi/2
    l1,l2=lstar(Dmin)-1e-12,lstar(Dmax)+1e-12
    PhiD=(1-l1)/(2*l1-1)+l2; cmin=2-Dmax
    I1,I2=I12(m0)
    return 0.99*rho*(S-L)*PhiD*(I1+S_psi*I2/cmin), dict(Dmin=Dmin,Dmax=Dmax,PhiD=PhiD,cmin=cmin,I1=I1,I2=I2)
if __name__=='__main__':
    for f in (0.1,0.2,0.4):
        r=run(0.5,f,Fr(5,1000)); S_psi,L_psi=r[1][0],r[1][1]
        print('rho=0.5 f=%s  Prop I (proved lambda, |T2|<=5e-3): S/psi*=%.4f L/psi*=%.4f'%(f,S_psi,L_psi))
        for m0 in (0.0,0.5,1.0,1.5,1.9):
            B,info=bound(0.5,S_psi,L_psi,m0)
            print('   m0=%.1f  bound=%.2e   (PhiD=%.3f I1=%.3f I2=%.3f)'%(m0,B,info['PhiD'],info['I1'],info['I2']))
    # reference: with the measured slope range of the computed fixed point (0.661..0.662 at f=0.4)
    for m0 in (0.0,1.0,1.9):
        B,_=bound(0.5,0.662,0.661,m0); print('measured slopes f=0.4, m0=%.1f bound=%.2e'%(m0,B))
