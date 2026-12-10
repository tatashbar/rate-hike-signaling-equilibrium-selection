# Compare a second run of code/dgt1 with the stored outputs of code/dgt1 (in the printed lines, 'mine' is the second run and 'stored' the stored output).
# Usage: python -I t11_dgt1_compare.py <dgt1 of the second run> <stored dgt1> <folder of the second run>
import sys, os, json, glob, re
import numpy as np
MY, WR, R3 = [os.path.abspath(p) for p in sys.argv[1:4]]
T0 = os.path.getmtime(os.path.join(MY, 'README.md')) + 3   # time of the copy of the folder: files not newer are copies, not results (driver.pid is rewritten at every restart)
SKIP = {'secs'}


def flat(d, pre=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items(): out.update(flat(v, pre + str(k) + '.'))
    elif isinstance(d, list):
        for i, v in enumerate(d): out.update(flat(v, pre + str(i) + '.'))
    else: out[pre[:-1]] = d
    return out


def cmp_json(a, b):
    fa, fb = flat(a), flat(b); ident = True; maxrel = 0.0; nd = []; keysdiff = sorted(set(fa) ^ set(fb))
    for k in set(fa) & set(fb):
        if k.split('.')[-1] in SKIP: continue
        x, y = fa[k], fb[k]
        if x == y: continue
        ident = False
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
            rel = abs(x - y) / max(abs(x), abs(y), 1e-300); maxrel = max(maxrel, rel)
            if rel > 1e-9: nd.append((k, x, y))
        else: nd.append((k, x, y))
    return ident, maxrel, nd, keysdiff


def last_json_lines(path):
    out = []
    if not os.path.exists(path): return out
    for ln in open(path, errors='replace'):
        ln = ln.strip()
        i = ln.find('{')
        if i >= 0 and ln.endswith('}'):
            try: out.append(json.loads(ln[i:]))
            except Exception: pass
    return out


print('== jobs'); dn = sorted(os.listdir(os.path.join(R3, 'done')))
print(len(dn), 'jobs done'); log = open(os.path.join(R3, 'driver.log')).read()
for ln in log.splitlines():
    if 'FAILED' in ln or 'SKIPPED' in ln or 'driver end' in ln or 'finished' in ln: print('  ', ln)
for d in dn: print('   %-40s %6s s' % (d[:-3], open(os.path.join(R3, 'done', d)).read()))

print('\n== centres (npy): max |mine - stored|')
for f in sorted(glob.glob(os.path.join(MY, 'nodeN_x_*.npy'))):
    w = os.path.join(WR, os.path.basename(f))
    if os.path.exists(w):
        a, b = np.load(f), np.load(w); print('  %-34s %.3e  (size %d) regenerated: %s' % (os.path.basename(f), abs(a - b).max(), a.size, os.path.getmtime(f) > T0))
for sub, f in (('', 'kc2_x2_0.5_1.05.npy'), ('', 'kc2_x2_0.5_1.08.npy'), ('', 'kc2_x3_0.5_1.03.npy'), ('semidisc', 'kc2_x3_0.7_1.17.npy'), ('semidisc', 'kc2n2_x3_0.9_2.3.npy')):
    a = np.load(os.path.join(MY, sub, f)); rho, ff = re.findall(r'_(0\.\d)_([\d.]+)\.npy', f)[0]
    xn = np.load(os.path.join(MY, 'nodeN_x_%s_%s_31_41.npy' % (rho, ff)))
    print('  %-26s unchanged input: %s; sup distance to my M_N centre 31/41: %.3e' % (f, np.array_equal(a, np.load(os.path.join(WR, sub, f))), abs(a - xn).max() if a.size == xn.size else float('nan')))

print('\n== json outputs: mine against stored')
pats = ['nodeN_kraw_*.json', 'hyp_cert_[0-9]*.json', 'hyp_cert_p_*.json', 'par_enc_*.json', 'semidisc/hyp_cert_p3_*.json', 'semidisc/enc2_*.json']
for pat in pats:
    for f in sorted(glob.glob(os.path.join(MY, pat))):
        rel = os.path.relpath(f, MY); w = os.path.join(WR, rel)
        a = json.load(open(f))
        if os.path.getmtime(f) <= T0: print('  %-62s NOT REGENERATED (copy of the stored file)' % rel); continue
        if not os.path.exists(w): print('  %-62s no stored file' % rel); continue
        b = json.load(open(w)); ident, mr, nd, kd = cmp_json(a, b)
        print('  %-62s %s  max rel diff %.1e  other diffs %d %s' % (rel, 'IDENTICAL' if ident and not kd else 'differs', mr, len(nd), kd[:4]))
        for k, x, y in nd[:6]: print('        %s: mine %s, stored %s' % (k, x, y))

print('\n== summaries')
for f in sorted(glob.glob(os.path.join(MY, 'nodeN_kraw_*.json'))):
    a = json.load(open(f)); print('  ', os.path.basename(f), {k: v for k, v in a.items() if not isinstance(v, (list, dict))})
for f in sorted(glob.glob(os.path.join(MY, 'hyp_cert_[0-9]*.json'))):
    a = json.load(open(f)); print('  ', os.path.basename(f), {k: a.get(k) for k in ('r', 'Dl_lo', 'Dbar', 'node_cond', 'D2_ok', 'all_ok')})
for f in sorted(glob.glob(os.path.join(MY, 'hyp_cert_p_*.json')) + glob.glob(os.path.join(MY, 'semidisc', 'hyp_cert_p3_*.json'))):
    a = json.load(open(f)); print('  ', os.path.basename(f), {k: a.get(k) for k in ('r', 'x', 'failures', 'fail_measure', 'fail_intervals', 'all_priors_ok', 'p_monotone', 'a_cond', 'secs')})

print('\n== Krawczyk tests for the exact-stage map: my log lines against the stored json')
W = {('0.5', '1.03'): 'kc2_kraw_0.5_1.03_0844.json', ('0.5', '1.05'): 'kc2_kraw_0.5_1.05_0717.json', ('0.5', '1.08'): 'kc2_kraw_1.08_0654.json',
     ('0.7', '1.17'): ['semidisc/kc2_kraw_0.7_1.17_1205_1.5e-6.json', 'semidisc/kc2_kraw_0.7_1.17_1205_1.7e-6.json'],
     ('0.9', '2.3'): ['semidisc/kc2_kraw_0.9_2.3_1238_2e-6.json', 'semidisc/kc2_kraw_0.9_2.3_1238_3e-6.json']}
for (rho, f), wf in W.items():
    name = ('kc2_kraw_%s_%s' if rho == '0.5' else 'kc2_kraw2_%s_%s') % (rho, f)
    mine = [j for j in last_json_lines(os.path.join(R3, 'logs', name + '.log')) if 'kappa' in j]
    wres = []
    for g in ([wf] if isinstance(wf, str) else wf): wres += json.load(open(os.path.join(WR, g)))['results']
    print('  ', name, ': my results', len(mine), ', stored', len(wres))
    for m in mine:
        ww = [x for x in wres if x['r'] == m['r']]
        if not ww: print('      r', m['r'], 'no stored row'); continue
        ww = ww[0]; ident, mr, nd, kd = cmp_json(m, ww)
        print('      r %-8g ok %s kappa %.6f max_rhs %.4e D_node_lo %.7f D_gt_1 %s | stored ok %s kappa %.6f max_rhs %.4e D_node_lo %.7f | %s, max rel diff %.1e'
              % (m['r'], m['ok'], m['kappa'], m['max_rhs'], m['D_node_lo'], m['D_gt_1'], ww['ok'], ww['kappa'], ww['max_rhs'], ww['D_node_lo'], 'IDENTICAL' if ident else 'differs', mr))

print('\n== other logs');
for n in ('check_nprime', 'qy_one', 'hyp_cert_p_kc2_0.5_1.05_31_321', 'hyp_cert_p_kc2_0.5_1.03_31_321', 'hyp_cert_p_kc2_0.5_1.08_31_321', 'hyp_cert_p_kc2_0.7_1.17_31_321', 'hyp_cert_p_kc2_0.9_2.3_31_321'):
    p = os.path.join(R3, 'logs', n + '.log')
    if not os.path.exists(p): print('  ', n, ': no log'); continue
    if n in ('check_nprime',):
        print('  ', n, ':'); [print('      ' + ln.rstrip()[:200]) for ln in open(p, errors='replace').read().splitlines()[-12:]]
    else:
        for j in last_json_lines(p): print('  ', n, {k: v for k, v in j.items() if k in ('ball', 'ok', 'lhs_ok_exact', 'theta', 'etaQ', 'lhs', 'fields_that_differ_from_stored', 'secs', 'r', 'x', 'failures', 'fail_measure', 'fail_intervals', 'all_priors_ok')})
