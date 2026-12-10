"""Second-order caps on the inflation rise along the stretch, from Prop stretchbound with v_b at the D1 cap."""
import mpmath as mp, json
mp.mp.dps = 30
D = mp.mpf(17) / 24; C = mp.mpf(55) / 432; a = mp.mpf(4); B = D + C
S = mp.sqrt(a * (a + 4 * D * (1 - D))); um, up = ((2 * D + a) - S) / (2 * (1 + a)), ((2 * D + a) + S) / (2 * (1 + a)); u0 = (D + a) / (1 + a)
k = a * D / (1 + a)
r = json.load(open('capall.json'))
pt = [o for o in r if o['rho'] == 0.5 and o['a'] == 4.0 and abs(o['D'] - 17/24) < 1e-9][0]
out = {}
for name, vb1, dl in [('uniform', pt['uniform']['vb_minus_1'], pt['uniform']['delta_b']), ('any_prior', pt['any_prior']['vb_minus_1'], pt['any_prior']['sup_delta_b'])]:
    vb = 1 + mp.mpf(vb1)
    J = (vb - 1) - (1 - up) * mp.log(1 + (vb - 1) / (1 - up))
    zhat = (vb - up) / (1 - up)            # stretch end over z_b
    dP_over_zb = k * zhat * J / (1 - um)   # upper bound with z* <= zhat
    out[name] = dict(vb_minus_1=float(vb - 1), delta_b=dl, ratio_bound=float(mp.mpf(dl) / (B - mp.mpf(dl))),
                     stretch_end_over_zb=float(zhat), dP_over_zb_upper=float(dP_over_zb))
print(json.dumps(out, indent=1)); json.dump(out, open('caps_numbers.json', 'w'), indent=1)
