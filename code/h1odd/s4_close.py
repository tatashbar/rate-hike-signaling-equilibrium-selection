"""Task 3: the closing inequality of Theorem 12 (close() copied from papers/.../code/theorem_h.py, with K_N a parameter).
Lemma Q: K_B <= K_N/(1-K_N eta); theta = eps(1+K_B alpha) < 1; K_c = (1+K_B alpha)/(1-theta);
(G3a): Y0 + theta r + (1/2) K_c Z2 r^2 <= r, Y0 = K_c ||delta||_w, ||delta||_w <= 4.75e-6 (certified).
Exact rationals as in theorem_h.py.  Reads the float constants from ../data/s2_kn_float.json, s3_eps_odd_64_4.json and,
if present, the certified K_N^odd from s5_kn_odd_64_160.json.  Usage: python3 s4_close.py -> ../data/s4_close.json"""
import sys, json, math, os
from fractions import Fraction as F
D = os.path.dirname(os.path.abspath(__file__)) + '/'
delta = F('4.75e-6')

def close(KN, eps, eta, alpha, Z2):
    KB = KN/(1 - KN*eta)
    t = 1 + KB*alpha
    theta = eps*t
    if theta >= 1: return dict(KB=KB, theta=theta, closes=False)
    Kc = t/(1 - theta); Y0 = Kc*delta
    disc = (1-theta)**2 - 2*Kc*Z2*Y0
    d = dict(KB=KB, theta=theta, Kc=Kc, Y0=Y0, disc=disc, closes=disc > 0)
    if disc > 0:
        sq = math.sqrt(float(disc))
        d['r'] = ((float(1-theta) - sq)/float(Kc*Z2), (float(1-theta) + sq)/float(Kc*Z2))
    return d

def eps_max(KN, eta, alpha, Z2):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo+hi)/2; d = close(KN, F(m), eta, alpha, Z2)
        if d['closes']: lo = m
        else: hi = m
    return lo

def fmt(d): return {k: (float(v) if not isinstance(v, (bool, tuple)) else v) for k, v in d.items()}

if __name__ == '__main__':
    s2 = json.load(open(D+'s2_kn_float.json'))['64/160']; s3 = json.load(open(D+'s3_eps_odd_64_4.json'))['summary']
    cert = None
    if os.path.exists(D+'s5_kn_odd_64_160.json'):
        c = json.load(open(D+'s5_kn_odd_64_160.json'))
        if c.get('odd_on_Xfinal'): cert = c['odd_on_Xfinal']['w_quarter']['bound']
    KNs = {'full certified 16.79': F('16.79'), 'full float %.4f' % s2['KN_full']: F(s2['KN_full']),
           'odd float %.4f' % s2['KN_odd']: F(s2['KN_odd'])}
    if cert: KNs['odd certified %.4f' % cert] = F(cert)
    out = dict(inputs=dict(KN_odd_float=s2['KN_odd'], KN_full_float=s2['KN_full'], KN_odd_cert=cert, eps_odd=s3['eps_odd'], eps_full=s3['eps_full'],
                           alpha_odd_PJ0=s3['alpha_odd_PJ0'], alpha_full_PJ0=s3['alpha_full_PJ0'], eta_odd=s3.get('eta_odd'), eta_full=s3.get('eta_full')), runs=[])
    print(json.dumps(out['inputs']))
    for name, KN in KNs.items():
        for Z2 in (10, 20):
            em = eps_max(KN, F('0.01'), F('1.2'), F(Z2))
            row = dict(KN=name, Z2=Z2, eps_max_at_eta01_alpha12=em)
            for tag, e in (('eps_odd', s3['eps_odd']), ('eps_full_0.019', 0.019), ('eps_full_computed', s3['eps_full'])):
                d = close(KN, F(e), F('0.01'), F('1.2'), F(Z2)); row[tag] = dict(eps=e, margin=em/e, **fmt(d))
            # at the measured float eta/alpha of the odd subspace
            if s3.get('eta_odd') is not None:
                d = close(KN, F(s3['eps_odd']), F(s3['eta_odd']), F(s3['alpha_odd_PJ0']), F(Z2)); row['all_float_odd'] = fmt(d)
                row['eps_max_float_eta_alpha'] = eps_max(KN, F(s3['eta_odd']), F(s3['alpha_odd_PJ0']), F(Z2))
            # largest Z2 that closes at eps = 0.019 (and at eps_odd), eta .01, alpha 1.2
            for tag, e in (('Z2max_eps0.019', 0.019), ('Z2max_eps_odd', s3['eps_odd'])):
                lo, hi = 0.0, 1e6
                for _ in range(80):
                    m = (lo+hi)/2
                    if close(KN, F(e), F('0.01'), F('1.2'), F(m))['closes']: lo = m
                    else: hi = m
                row[tag] = lo
            out['runs'].append(row)
            print('%-26s Z2=%2d  eps_max=%.4f | eps_odd=%.4f: closes=%s theta=%.3f Kc=%.2f margin=%.2f | eps=0.019: closes=%s theta=%.3f r=%s' % (
                name, Z2, em, s3['eps_odd'], row['eps_odd']['closes'], row['eps_odd']['theta'], row['eps_odd'].get('Kc', float('nan')), em/s3['eps_odd'],
                row['eps_full_0.019']['closes'], row['eps_full_0.019']['theta'], row['eps_full_0.019'].get('r')))
    json.dump(out, open(D+'s4_close.json', 'w'), indent=1, default=float)
