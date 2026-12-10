"""Interval-arithmetic check of Step 3 of the proof of Proposition prop:flooredge
(supplement): at B=1/2, a=1, lo=-1 (C=0, uniform types) the top point of the
ellipse Gamma = {h=0} lies on the lower arc, i.e. c*zbar - rbar > 0.

rbar is the closed form of the proposition; at the top point dh/dz=0, which is
linear in z and gives zbar. Everything is evaluated in outward-rounded interval
arithmetic (mpmath.iv); the script also encloses h(rbar,zbar), which must contain 0.
Run:  cd /tmp && python3 -I <path>/flooredge_top_cert.py
"""
from mpmath import iv, mpf
iv.dps = 50
B = iv.mpf(1) / 2
a = iv.mpf(1)
lo = iv.mpf(-1)
# conventional slope c = u_+ (C=0, D=B)
Sig = iv.sqrt(a * (a + 4 * B * (1 - B)))
c = (2 * B + a + Sig) / (2 * (1 + a))
K = a * (1 - c)
rbar = B * lo * ((2 * c - B) - iv.sqrt((1 - c) * (B ** 2 + 4 * a * c))) / (B ** 2 + 4 * (c * (1 + a) - B - a))
# dh/dz = 0 at the top point:  z (B^2/4 + a - K) = r (B/2 + a) - B^2 lo / 4
zbar = (rbar * (B / 2 + a) - B ** 2 * lo / 4) / (B ** 2 / 4 + a - K)
mu = (lo + zbar) / 2
h = (B * mu - rbar) ** 2 + a * (zbar - rbar) ** 2 - K * zbar ** 2
margin = c * zbar - rbar
print('c     ', c)
print('rbar  ', rbar)
print('zbar  ', zbar)
print('h(rbar,zbar) encloses 0:', h.a <= 0 <= h.b, ' width', h.delta)
print('c*zbar - rbar', margin)
ok = (h.a <= 0 <= h.b) and margin.a > 0 and zbar.b < 0 and zbar.a > lo.b
print('CERTIFIED: top point on the lower arc' if ok else 'NOT CERTIFIED')
