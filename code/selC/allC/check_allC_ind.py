import numpy as np
B,C,a,y,e=0.98,0.196,5.,0.64,0.0205
lo,hi=-1.,1.
D=B-C; u=((2*D+a)+np.sqrt((2*D+a)**2-4*(1+a)*D*D))/(2*(1+a)); c=C+u; K=a*(1-u); b=(1+a)*u-D-a
den=D*D+C*((1+a)*u-a); xi=2*b*u/den; zeta=D*D*c/(u*den); A=(u-D)*y
z1,z2=y-e,y+e; mp=y+(A-np.sqrt(A*A-a*u*e*e))/D; rp=u*y+C*mp
L=lambda r,m,z:(B*m-r)**2+a*(z+C*m-r)**2
zs=np.linspace(lo,hi,400001); inp=(zs>=z1)&(zs<=z2)
U=np.where(inp,L(rp,mp,zs),K*zs**2)
print('u',u,'c',c,'z1,z2',z1,z2,'mp',mp,'rp',rp,'cz1',c*z1,'cz2',c*z2)
# IC: best on-path deviation
on=np.unique(np.r_[c*zs[~inp][::20]]); 
icv=max((U-L(c*zp,zp,zs)).max() for zp in zs[~inp][::200]); icv=max(icv,(U-L(rp,mp,zs)).max())
print('IC violation',icv)
# Indifference at ends
print('end indiff',L(rp,mp,z1)-K*z1**2,L(rp,mp,z2)-K*z2**2)
worst=-1;bad=0
q2=B*B+a*C*C
for r in np.r_[np.linspace(c*z1,c*z2,201)[1:-1], c*hi+np.linspace(1e-6,1,50), c*lo-np.linspace(1e-6,1,50)]:
    if r>c*hi: bel=hi
    elif r<c*lo: bel=lo
    else: bel=zeta*r/c
    g=(U-L(r,bel,zs)).max(); worst=max(worst,g)
    if c*z1<r<c*z2:
        q1=-2*B*r+2*a*C*(zs-r); q0=r*r+a*(zs-r)**2-U; disc=q1*q1-4*q2*q0
        right=np.where(disc>=0,(-q1+np.sqrt(np.maximum(disc,0)))/(2*q2),-np.inf)
        j=np.argmax(right)
        # D1 support check: weak gain set of zeta y' vs strict gains of others at its right end
        if abs(zs[j]-bel)>1e-5 or right[j]>=hi: bad+=1
print('max gain under stated beliefs',worst,'witness mismatches',bad)
P1=(B-c)*z1; Pp=B*mp-rp; P2=(B-c)*z2
print('P just below pool',P1,'P in pool',Pp,'P just above',P2,'jump at z1',Pp-P1,'jump at z2',P2-Pp)
