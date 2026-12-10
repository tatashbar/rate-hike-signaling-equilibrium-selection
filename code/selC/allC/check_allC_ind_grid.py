import numpy as np
def run(B,C,a,lo=-1.,hi=1.):
    D=B-C; u=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); c=C+u; K=a*(1-u); b=(1+a)*u-D-a
    den=D*D+C*((1+a)*u-a); xi=2*b*u/den; zeta=D*D*c/(u*den)
    y=0.6/(1+xi); A=(u-D)*y
    e=0.5*min((1-zeta)/(1+zeta)*y, D*A/(a*u), A/np.sqrt(a*u), hi/(1+xi)-y)
    z1,z2=y-e,y+e; mp=y+(A-np.sqrt(A*A-a*u*e*e))/D; rp=u*y+C*mp
    L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
    zs=np.linspace(lo,hi,200001); inp=(zs>=z1)&(zs<=z2)
    U=np.where(inp,L(rp,mp,zs),K*zs**2)
    worst=-1;bad=0;out=0
    for r in np.linspace(c*z1,c*z2,61)[1:-1]:
        bel=zeta*r/c
        worst=max(worst,(U-L(r,bel,zs)).max())
        # exact weak-gain interval in m: q2 m^2 + q1 m + q0 <= 0
        q2=B*B+a*C*C; q1=-2*B*r+2*a*C*(zs-r); q0=r*r+a*(zs-r)**2-U
        disc=q1*q1-4*q2*q0; ok=disc>=0
        right=np.where(ok,(-q1+np.sqrt(np.maximum(disc,0)))/(2*q2),-np.inf)
        j=np.argmax(right); 
        if abs(zs[j]-bel)>2e-5: bad+=1
        if right[j]>=hi: out+=1
    return dict(CD=round(C/D,3),maxgain=worst,mismatch=bad,right_end_beyond_hi=out)
for p in [(.5,.3,1),(.5,.1,1),(.7,.6,20),(.95,.05,2),(.2,.19,.05),(.5,.001,1)]:
    print(p,run(*p),flush=True)
