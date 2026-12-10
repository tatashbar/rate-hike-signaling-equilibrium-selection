"""LaTeX rows for Table tab:onesided of the supplement (Section app:onesided), from out/table.json (built by table.py).
Run: python3 -I make_tex.py > out/tex_rows.txt"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'out', 'table.json')))
order = lambda r: (round(r['s'], 3), r['rho'], r['q'], {'freeze': 0, 'max': 1, 'poolA': 2}[r['mode']], r['phi'])
def sfrac(s):
    return {0.2: '0.2', 0.333: '1/3', 0.5: '1/2'}.get(round(s, 3), '%g' % s)
def f(x, n=4):
    if abs(x) < 0.5 * 10 ** (-n):
        if x == 0 or abs(x) < 1e-9:
            return '0'
        m, e = ('%.1e' % abs(x)).split('e')
        return '$%s%s\\times10^{%d}$' % ('-' if x < 0 else '', m, int(e))
    return ('$%+.*f$' % (n, x)).replace('+', '') if x < 0 else '%.*f' % (n, x)
print('% s & q & floor-period play & binding freq & mean pi & min Pi\' & min X\' & C(p) range & max Dl & backfire & dpi & dE x_t & dE pi_{t+1} & dE x_{t+1} & mass G\'<0 & mass C<0 & mass dEx_{t+1}<0')
for r in sorted(T, key=order):
    play = 'freeze' if r['mode'] == 'freeze' else ('max, $\\phi=%g$' % r['phi'] if r['mode'] == 'max' else 'pool A, $\\phi=%g$' % r['phi'])
    print('%s & %g & %s & %.3f & %s & %s & %s & [%s, %s] & %.3f & %.3f & %s & %s & %s & %s & %.2f & %.2f & %.2f\\\\' % (
        sfrac(r['s']), r['q'], play, r['bind_freq'], f(r['Pi_mean'], 4), f(r['dPi_min'], 4), f(r['dX_min'], 4),
        f(r['C0_min'], 4), f(r['C0_max'], 4), r['Dl_max'], r['back_max'], f(r['avg_dpi'], 4), f(r['avg_dEx0'], 3),
        f(r['avg_dEpi1'], 4), f(r['avg_dEx1'], 4), r['mass_Gneg'], r['mass_C0neg'], r['mass_dEx1neg']))
