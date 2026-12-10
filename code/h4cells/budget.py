"""(H3) is not needed. Exact rational arithmetic, same constants and closing inequality as code/theorem_h.py:
(G3a)  Y0 + theta r + (1/2) K_c Z2 r^2 <= r,  Y0 = K_c ||delta||_w,  at the paper's r = 6e-4 and thresholds
eps .05, eta .01, alpha 1.2, Z2 20, K_N^odd 3.622 (certified).
1. Largest ||delta||_w that still closes at r = 6e-4.
2. Route A (keep Lemma B'): the C2 thresholds that budget allows.
3. Route B (drop Lemma B' and (H3)): between two samples at distance <= h_s, |delta(p)| <= max sampled |delta| + Lip(delta) h_s/2,
   with Lip(delta) bounded by the u_N part of (H5): Lip(T(u_N)-u_N)_Pi <= 1e-4, Lip(T(u_N)-u_N)_X <= 1e-3."""
from fractions import Fraction as F
import math
KN = F('3.622'); eps, eta, alpha, Z2 = F('0.05'), F('0.01'), F('1.2'), F('20'); r = F('6e-4')
hs = F('0.0171'); dPmax, dXmax = F('1.882e-6'), F('1.882e-5')   # certified sample maxima (Theorem F), rounded up
cPi, cX = F('2.2e-10'), F('1.2e-9')                              # certified certain-part addition (remark after Lemma B')
KB = KN/(1-KN*eta); t = 1+KB*alpha; theta = eps*t; Kc = t/(1-theta)
Y0max = r*(1-theta) - Kc*Z2*r*r/2; dmax = Y0max/Kc
print(f'K_c = {float(Kc):.5g}, theta = {float(theta):.5g}')
print(f'1. largest ||delta||_w closing at r = 6e-4: {float(dmax):.5g}  (paper uses 4.75e-6: {float(dmax/F("4.75e-6")):.1f}x room)')
C2P = 8*(dmax-dPmax-cPi)/hs**2; C2X = 8*(4*dmax-dXmax-cX)/hs**2
print(f'2. route A: (H3) needs only C2_Pi <= {float(C2P):.4g}, C2_X <= {float(C2X):.4g} (float values 1.34e-4, 1.31e-3: margins {float(C2P/F("1.34e-4")):.0f}, {float(C2X/F("1.31e-3")):.0f})')
LP, LX = F('1e-4'), F('1e-3')
dP = dPmax + LP*hs/2; dX = dXmax + LX*hs/2; dw = max(dP, dX/4)
print(f'3. route B: |delta_Pi| <= {float(dP):.5g}, |delta_X| <= {float(dX):.5g}, ||delta||_w <= {float(dw):.5g} <= {float(dmax):.5g}: {dw <= dmax}')
Y0 = Kc*dw; disc = (1-theta)**2 - 2*Kc*Z2*Y0; sq = math.sqrt(float(disc))
rlo = (float(1-theta)-sq)/float(Kc*Z2); rhi = (float(1-theta)+sq)/float(Kc*Z2)
print(f'   Y0 = {float(Y0):.4g}; closing interval r in [{rlo:.4g}, {rhi:.4g}], contains 6e-4: {rlo <= 6e-4 <= rhi}')
print(f'   largest Lip(delta) bounds route B allows: Pi {float(2*(dmax-dPmax)/hs):.4g}, X {float(2*(4*dmax-dXmax)/hs):.4g} (float at u_N: 2.11e-5, 2.10e-4)')
Z2max = 2*(r*(1-theta)-Y0)/(Kc*r*r)
print(f'4. with route B, (H4) could be relaxed to Z2 <= {float(Z2max):.4g} at r = 6e-4 (paper threshold 20, float about 2.7 to 10)')
