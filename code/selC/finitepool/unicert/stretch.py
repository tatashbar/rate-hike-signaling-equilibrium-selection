"""Size of the backfire stretch (interval arithmetic): from z2 to the type where v = w/z = 1."""
import sys
from fractions import Fraction as Fr
from cert_uniform import profile, zofq
from mpmath import iv
for h in sys.argv[1:]:
    P = profile('1/5', Fr(h), Fr(h)); zv = zofq(P, 1-P['up']); z2 = P['z2']
    dr = (1+P['C'])*zv - P['rb']; dP = (P['D']-1)*zv - z2*(P['D']-P['vb'])
    jump_r = P['rb'] - P['rp']; jump_P = (P['D']*z2 - P['wb']) - (P['D']*P['y'] - P['wp'])
    f = lambda x: '[%.6e, %.6e]' % (float(x.a), float(x.b))
    print(f'h={h}: stretch z in [{float(z2.a):.6f}, {f(zv)}], rate rises {f(dr)}, inflation rises {f(dP)}; '
          f'at the jump into the stretch: rate +{f(jump_r)}, inflation {f(jump_P)}')
