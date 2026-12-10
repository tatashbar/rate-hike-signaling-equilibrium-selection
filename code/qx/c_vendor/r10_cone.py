# Round 10, Corollary I1': Proposition I with the PROVED lambda range from Proposition Lambda:
#   lambda in [a/(1+a), lambda*(D_max)],  D_max = 1/2 + S/(2 psi*)  (Lemma U),  lambda*(D) the band root of Phi(.,D)=0.
# Monotone iteration S_k -> lambda_hi,k -> S_{k+1}; every iterate is a valid bound. Exact rationals; lambda* enclosed by bisection.
from fractions import Fraction as Fr
import sys; sys.path.insert(0,'.')
from r9_cone2 import cone,b,k
from r2_qcurve import qstar
from r3_qM import qM
a=Fr(1)
def Phi(l,D): return a*D*(1-l)/((1+a)*l-a)-l*(1-D)
def lstar_up(D,n=60):   # rational upper enclosure of the band root (Phi decreasing in l)
    lo,hi=a/(1+a),Fr(1)
    for _ in range(n):
        mid=(lo+hi)/2
        if Phi(mid,D)>0: lo=mid
        else: hi=mid
    return hi
def run(rho,f,eps,iters=40):
    rr=Fr(str(rho)); psis=k/(b*rr)
    qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,1.0)[0]; q=Fr(qm+f*(qs-qm)).limit_denominator(10**9)
    lam_hi=Fr(1); res=None
    for _ in range(iters):
        r=cone(rr,q,a/(1+a),lam_hi,eps,eps)
        if r is None: return None
        res=r; S=r[0]
        if S>=psis: return ('S>=psi*',[float(x) for x in (r[0]/psis,r[1]/psis,r[2])],float(lam_hi))
        new=lstar_up(Fr(1,2)+S/(2*psis))
        if new>=lam_hi: break
        lam_hi=Fr(new).limit_denominator(10**12)+Fr(1,10**12)
    S,L,z=res; ok=S<psis and L>-psis and z>=0
    return (ok,[round(float(x),4) for x in (S/psis,L/psis,z)],round(float(lam_hi),4))
if __name__=='__main__':
    for rho in (0.5,0.7,0.9):
        for eps in (Fr(0),Fr(1,1000),Fr(5,1000)):
            best=None
            for i in range(0,201):
                f=i/200; r=run(rho,f,eps)
                if r is None or r[0] is not True: break
                best=(f,r)
            print(rho,float(eps),'D3 for f in [0,%s]'%(best[0] if best else None),best[1] if best else r)
