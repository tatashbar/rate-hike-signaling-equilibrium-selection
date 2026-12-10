# Exact constants of the q=0 sensitivity kernel for the computed model (a=1, s=1/2, uniform components),
# with interval arithmetic (mpmath.iv) for the two inequalities used in Proposition locq0.
import mpmath as mp
iv=mp.iv; iv.dps=40
r2=iv.sqrt(2)
lam0=1/r2; PhiD=r2; k=4+2*r2          # lambda0=1/sqrt2, Phi_D=sqrt2, k=-Phi_lambda/(1-s)=4+2sqrt2
alpha=(k-1)*iv.mpf(2)**(1-k)/((k-2)*(k-3)); b0=1/(2*(k-2)); b1=-1/(2*(k-3))
print('omega\'(0)=b0=',b0,'  omega\'(2)=',alpha*iv.mpf(2)**(k-2)+b0+2*b1)
# G(2) = 1/(k-3) - (k-1) H_{k-2}/(2(k-2)(k-3)); H_x = sum_{j>=1} x/(j(j+x)); enclose with tail bound x/N
x=k-2; N=4000
Hs=sum(x/(iv.mpf(j)*(j+x)) for j in range(1,N+1)); H=Hs+iv.mpf([0,1])*x/N
G2=1/(k-3)-(k-1)*H/(2*(k-2)*(k-3))
print('H_{k-2} in',H); print('G(2) in',G2)
# G(1) = alpha*S1 + b0*ln2 + b1*(2ln2-1), S1=sum_{j>=0} 2^{-(j+1)}/(k-1+j), tail <= 2^{-(J+1)}/(k-1)
J=200
S1=sum(iv.mpf(2)**(-(j+1))/(k-1+j) for j in range(J))+iv.mpf([0,1])*iv.mpf(2)**(-J)/(k-1)
G1=alpha*S1+b0*iv.log(2)+b1*(2*iv.log(2)-1)
print('G(1) in',G1)
kmin=lam0/2+PhiD*G2
print('lower bound on kappa: lam0/2+Phi_D*G(2) in',kmin)
print('checks: G(2)>-1/4:',G2.b>-0.25 and G2.a>-0.25,' G(1)>=0:',G1.a>0,' kappa_min>0:',kmin.a>0)
