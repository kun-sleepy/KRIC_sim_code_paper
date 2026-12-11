# -*- coding: utf-8 -*-
"""Collect the stable-window track RMS of every run into one three-column table."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')

CASES = ('clean', 'white', 'sine')
FILES = {
    ('GM-RIC', 'clean'): ('run_Koopman_RICComp_multiSin_verify.log', r'RIC track\s+([\d.]+)'),
    ('GM-RIC', 'white'): ('run_Koopman_RICComp_multiSin_dis_verify.log', r'RIC track\s+([\d.]+)'),
    ('GM-RIC', 'sine'): ('run_Koopman_RICComp_multiSin_SinDis_verify.log', r'RIC track\s+([\d.]+)'),

    ('prediction-only', 'clean'): ('run_Koopman_preComp_multiSin_verify.log', r'preComp track\s+([\d.]+)'),
    ('prediction-only', 'white'): ('run_Koopman_preComp_multiSin_dis_verify.log', r'preComp track\s+([\d.]+)'),
    ('prediction-only', 'sine'): ('run_Koopman_preComp_multiSin_SinDis_verify.log', r'preComp track\s+([\d.]+)'),

    ('lin-invHyste + RIC', 'clean'): ('run_lin_invHyste_RIC_multiSin_verify.log', r'INV-RIC track\s+([\d.]+)'),
    ('lin-invHyste + RIC', 'white'): ('run_lin_invHyste_RIC_multiSin_dis_verify.log', r'INV-RIC track\s+([\d.]+)'),
    ('lin-invHyste + RIC', 'sine'): ('run_lin_invHyste_RIC_multiSin_SinDis_verify.log', r'INV-RIC track\s+([\d.]+)'),
}

ILC = {'clean': ('run_OfflineILC_multiSin_verify.log', r'stable track\s+([\d.]+) nm'),
       'white': ('run_OfflineILC_multiSin_dis_verify.log', r'ILC\+dist\s+([\d.]+)'),
       'sine': ('run_OfflineILC_multiSin_SinDis_verify.log', r'ILC\+dist\s+([\d.]+)')}

PID = {'clean': ('run_OfflineILC_multiSin_verify.log', r'stable track\s+([\d.]+) nm'),
       'white': ('run_OfflineILC_multiSin_dis_verify.log', r'PID\+dist\s+([\d.]+)'),
       'sine': ('run_OfflineILC_multiSin_SinDis_verify.log', r'PID\+dist\s+([\d.]+)')}


def grab(fname, pat, pick='last'):
    p = os.path.join(RES, fname)
    if not os.path.exists(p):
        return None
    v = re.findall(pat, open(p, encoding='utf-8', errors='ignore').read())
    if not v:
        return None
    v = [float(x) for x in v]
    return v[0] if pick == 'first' else v[-1]


def ilc_val(case):
    f, pat = ILC[case]
    if case == 'clean':
        v = re.findall(pat, open(os.path.join(RES, f), encoding='utf-8',
                                 errors='ignore').read())
        return min(float(x) for x in v[1:]) if len(v) > 1 else None
    return grab(f, pat)


def pid_val(case):
    f, pat = PID[case]
    if case == 'clean':
        return grab(f, pat, 'first')
    return grab(f, pat)


rows = [('PID', [pid_val(c) for c in CASES])]
for m in ('GM-RIC', 'lin-invHyste + RIC', 'prediction-only'):
    rows.append((m, [grab(*FILES[(m, c)]) for c in CASES]))
rows.append(('offline ILC (best trial)', [ilc_val(c) for c in CASES]))

print('%-24s %10s %10s %10s' % ('method', 'clean', 'white', 'sine'))
lines = ['method,clean_nm,white_nm,sine_nm']
for name, v in rows:
    cells = ['%.1f' % x if x else '' for x in v]
    print('%-24s %10s %10s %10s' % (name, *cells))
    lines.append('%s,%s' % (name, ','.join(cells)))

with open(os.path.join(RES, 'summary.csv'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('\nsaved -> results/summary.csv')
