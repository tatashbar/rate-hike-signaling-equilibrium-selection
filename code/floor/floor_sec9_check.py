"""Check of THEOREM_floor.md section 9 (uniform types, lo=-1 by homogeneity)."""
import numpy as np
lo=-1.0
def cc(B,a): return ((2*B+a)+np.sqrt((2*B+a)**2-4*(1+a)*B*B))/(2*(1+a))
worst=dict(topadm=1e9,rbar=0,arcneg=0,zc=0,n=0)
for B in np.linspace(0.02,0.98,49):
    for a in np.geomspace(0.01,100,60):
        c=cc(B,a); K=a*(1-c)
        # h(r,z)=(B(lo+z)/2-r)^2+a(z-r)^2-Kz^2 ; as quadratic in z for fixed r: coefficients
        # expand: (B z/2 + (B lo/2 - r))^2 + a(z-r)^2 - K z^2
        def zroots(r):
            A2=B*B/4+a-K; A1=B*(B*lo/2-r)-2*a*r; A0=(B*lo/2-r)**2+a*r*r
            d=A1*A1-4*A2*A0; return A2,A1,A0,d
        # rbar: d(r)=0 larger root, scan
        rs=np.linspace(2*c*lo,0,200001); A2,A1,A0,d=zroots(rs); ok=d>=0
        rbar_num=rs[ok].max()
        E=B*B+4*(c*(1+a)-B-a); rbar=B*lo*((2*c-B)-np.sqrt((1-c)*(B*B+4*a*c)))/E
        worst['rbar']=max(worst['rbar'],abs(rbar-rbar_num))
        A2,A1,A0,d=zroots(rbar); ztop=-A1/(2*A2)
        worst['topadm']=min(worst['topadm'],c*ztop-rbar)   # >0 means admissible side
        # parametrize ellipse; J on arc from Z** to Z* not containing p_c
        th=np.linspace(0,2*np.pi,20001)[:-1]
        # sample points: for r in range with d>0, two z roots
        rr=rs[ok]; A2,A1,A0,dd=zroots(rr); z1=(-A1-np.sqrt(dd))/(2*A2); z2=(-A1+np.sqrt(dd))/(2*A2)
        R=np.r_[rr,rr]; Z=np.r_[z1,z2]
        P0=B*(lo+Z)/2-R; P1=(B-c)*Z; J=P1-P0
        adm=(R<c*Z)&(Z>lo)
        zstar=B*lo/(4+B-4*c)
        # arc A-: admissible points with z below Z*'s z? check: negative J exists among admissible points
        worst['arcneg']=max(worst['arcneg'],np.min(J[adm]))  # want <0 for all (B,a)
        worst['n']+=1
print(worst)
