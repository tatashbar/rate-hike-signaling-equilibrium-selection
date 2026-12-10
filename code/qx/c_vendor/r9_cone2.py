# Round 9, Proposition I: conditional a-priori slope bounds.
# Hypotheses (H-lambda): lambda in [lo,hi] on the band; (H-T2): T2 in [-Tm,Tp]. Output: [L,S] for Pi', z for (X+sigma Pi)'.
# All arithmetic in exact rationals (fractions) given rational inputs, so the only non-rigorous inputs are the hypotheses.
from fractions import Fraction as Fr
import sys; sys.path.insert(0,'.')
from r2_qcurve import qstar
from r3_qM import qM
b,k,sg=Fr(99,100),Fr(1,10),Fr(1)
def solve2(M,r):
    (a11,a12),(a21,a22)=M; det=(1-a11)*(1-a22)-a12*a21
    return ((1-a22)*r[0]+a12*r[1])/det, (a21*r[0]+(1-a11)*r[1])/det
def specrad_ok(M):
    (a11,a12),(a21,a22)=M  # nonnegative 2x2: rho(M)<1 iff a11<1, a22<1, (1-a11)(1-a22)>a12 a21
    return a11<1 and a22<1 and (1-a11)*(1-a22)>a12*a21
def cone(rho,q,lo,hi,Tm,Tp):
    c=rho*(1+b+k*sg); d=b*rho**2
    # step 1: lower row with hi (valid whatever the sign of L0); if the bound is >=0, L0>=0 and the lo row is valid.
    out={}
    for tag,lam_low in (('hi',hi),('lo',lo)):
        M=((q*c+(1-q)*b*rho*hi, q*d),(q*d, q*c+(1-q)*b*rho*lam_low))
        if not specrad_ok(M): out[tag]=None; continue
        S,mL=solve2(M,(q*k+(1-q)*Tp, -q*k+(1-q)*Tm)); out[tag]=(S,-mL)
    if out['hi'] is None or out['hi'][1]<0: return None
    S,L=out['lo']
    # (X+sigma Pi)' lower bound z: z = q(rho z + 1 + sg(cL - dS + k)) + (1-q)[b rho min((1+sg k)lo-1,0) S + b rho max((1+sg k)lo-1,0)*L ... ]/k - (1-q)(1+sg k)Tm/k
    w_lo=(1+sg*k)*lo-1; w_hi=(1+sg*k)*hi-1
    # min over lambda in [lo,hi], A in [L,S] (L>=0) of w(lambda)*A
    mn=min(w_lo*L,w_lo*S,w_hi*L,w_hi*S)
    zu=(b*rho*mn-(1+sg*k)*Tm)/k
    z=(q*(1+sg*(c*L-d*S+k))+(1-q)*zu)/(1-q*rho)
    return S,L,z
rows=[(0.5,0.1,0.8286,0.8376,9.05e-07,1.57e-09),(0.5,0.4,0.7158,0.8694,2.41e-04,5.34e-08),(0.5,0.7,0.6703,0.9194,1.55e-03,1.83e-06),(0.5,0.95,0.6496,0.9800,4.40e-03,3.63e-06),
      (0.7,0.1,0.7727,0.7813,2.58e-06,4.24e-10),(0.7,0.4,0.6647,0.8118,3.02e-04,6.49e-08),(0.7,0.7,0.6272,0.8562,1.99e-03,1.97e-06),(0.7,0.95,0.6095,0.9190,5.42e-03,2.22e-05),
      (0.9,0.1,0.7147,0.7323,1.46e-06,3.43e-09),(0.9,0.4,0.6216,0.7459,1.56e-04,1.14e-10),(0.9,0.7,0.5947,0.7621,6.51e-04,3.96e-09),(0.9,0.95,0.5827,0.7787,1.21e-03,1.95e-07)]
def R(x,up): # outward rounding of measured inputs to 4 sig. places of slack
    return Fr(x).limit_denominator(10**8)*(Fr(101,100) if up else Fr(99,100)) if x>0 else Fr(x).limit_denominator(10**8)*(Fr(99,100) if up else Fr(101,100))
if __name__=="__main__":
    print("rho f | q | S/psi* | L*beta*rho/kappa | z=(X+sig Pi)' lower bound | D3 holds (conditional)")
    import math
    for rho,f,lo,hi,Tm,Tp in rows:
        rr=Fr(str(rho)); qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,1.0)[0]; q=Fr(qm+f*(qs-qm)).limit_denominator(10**9)
        lo_,hi_=R(lo,False),min(R(hi,True),Fr(1)); Tm_,Tp_=R(Tm,True)*2,R(Tp,True)*2+Fr(1,10**6)   # T2 range doubled + slack
        res=cone(rr,q,lo_,hi_,Tm_,Tp_); psis=k/(b*rr)
        if res is None: print(rho,f,'| no invariant cone'); continue
        S,L,z=res; ok=(S<psis) and (L>-psis) and (z>=0)
        print(rho,f,'| %.4f | %.4f | %.4f | %.4f | %s'%(float(q),float(S/psis),float(L/psis),float(z),ok))
