import random
def Tp(B,C,a,b):
    g=1-C*b; N=(B*b-1)**2+a*g*g
    dN=2*B*(B*b-1)-2*a*C*g
    return (dN*a*g - N*(-a*C))/(a*g)**2
random.seed(3)
for region in ['0<D<1','D<0','D>1']:
    st={}
    for _ in range(200000):
        Bv=random.uniform(0,3); Cv=random.uniform(0,3); av=10**random.uniform(-2,2); D=Bv-Cv
        if region=='0<D<1' and not (0<D<1): continue
        if region=='D<0' and not D<0: continue
        if region=='D>1' and not D>1: continue
        disc=av*(av+4*D*(1-D))
        if disc<0: continue
        for sgn in (1,-1):
            u=((2*D+av)+sgn*disc**0.5)/(2*(1+av)); c=u+Cv
            if c<=0: continue
            t=Tp(Bv,Cv,av,1/c)
            k=('conv' if c>Bv else 'bf')+('_E-stable' if t<1 else '_E-unstable'); st[k]=st.get(k,0)+1
    print(region,st)
