"""Item 4: the caps of Cor. topgap(b) from the CERTIFIED bound delta_b <= 0.0639 (cert_cap_anyprior.py), in interval
arithmetic, at rho = 1/2, a = 4, D = 17/24, C = 55/432 (B = D + C).  Prop. stretchbound:
 (iv) v_b - 1 = (1+a)(v_b - u0) delta_b/(aD), so v_b = (1 - c u0)/(1 - c) with c = (1+a) delta_b/(aD) (increasing in delta_b);
      rate form: dP <= delta_b/(B - delta_b) * dr;
 (ii),(iii) level form: dP <= k z* J/(1-u_-), z* <= z_b (v_b-u_+)/(1-u_+), J = (v_b-1) - (1-u_+) ln(1+(v_b-1)/(1-u_+)),
      all increasing in v_b.  Also the same quantities at the numerical values in caps_numbers.json, for comparison."""
import mpmath as mp, json, sys
iv = mp.iv; iv.dps = 30
D = iv.mpf(17) / 24; C = iv.mpf(55) / 432; a = iv.mpf(4); B = D + C
S = iv.sqrt(a * (a + 4 * D * (1 - D))); um = ((2 * D + a) - S) / (2 * (1 + a)); up = ((2 * D + a) + S) / (2 * (1 + a))
u0 = (D + a) / (1 + a); k = a * D / (1 + a)
def caps(dl):
    dl = iv.mpf(dl); c = (1 + a) * dl / (a * D); vb = (1 - c * u0) / (1 - c)
    J = (vb - 1) - (1 - up) * iv.log(1 + (vb - 1) / (1 - up)); zh = (vb - up) / (1 - up)
    return dict(delta_b=str(dl), vb_minus_1_upper=float((vb - 1).b), ratio_upper=float((dl / (B - dl)).b),
                stretch_end_over_zb_upper=float(zh.b), dP_over_zb_upper=float((k * zh * J / (1 - um)).b))
out = {'certified_any_prior': caps('0.0639')}
for name, dl in [('numerical_any_prior', '0.0638253854869552'), ('numerical_uniform', '0.018881536768011638')]:
    out[name] = caps(dl)
print(json.dumps(out, indent=1))
