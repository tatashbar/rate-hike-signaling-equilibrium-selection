import numpy as np
rng=np.random.default_rng(1)
lo=-1.0
bad=0
for t in range(20000):
    B=rng.uniform(0.01,0.99); a=np.exp(rng.uniform(-4,4))
    c=((2*B+a)+np.sqrt((2*B+a)**2-4*(1+a)*B*B))/(2*(1+a))
    K=a*(1-c)
    E=B*B+4*(c*(1+a)-B-a)
    rb=B*lo*((2*c-B)-np.sqrt((1-c)*(B*B+4*a*c)))/E
    # h(r,z) quadratic in z for uniform mu=(lo+z)/2
    # h = (B(lo+z)/2 - r)^2 + a(z-r)^2 - K z^2
    A2=B*B/4+a-K; A1=lambda r: 2*(B/2)*(B*lo/2-r)-2*a*r; A0=lambda r:(B*lo/2-r)**2+a*r*r
    disc=lambda r: A1(r)**2-4*A2*A0(r)
    # check rb is max r with disc>=0
    if abs(disc(rb))>1e-9*(1+abs(A1(rb))**2): bad+=1; continue
    if disc(rb+1e-7)>0 and disc(rb-1e-7)>0: bad+=1;continue
    zt=-A1(rb)/(2*A2)
    if not (rb< c*zt and lo<zt<0 and rb>c*lo): bad+=1; print(B,a,rb,zt,c*zt)
print('bad',bad)
