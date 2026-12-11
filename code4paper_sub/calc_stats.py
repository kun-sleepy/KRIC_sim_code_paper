# -*- coding: utf-8 -*-
"""calc_stats.py -- RMS and peak |e| of every method on the six-frequency
mixed-sine case, read straight from the exported .mat files.

The error vector used is `e_track` (r - y on the reporting window), the same
series every verify script writes and plots.  Output: console table plus
results/stats_rms_max.csv.
"""
import os

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'paper_data')
RES = os.path.join(HERE, 'results')

CASES = [('clean', 'clean (no disturbance)', ''),
         ('white', 'white force +-0.3 N', '_dis'),
         ('sine', 'two-tone 10/22 Hz, 0.6 N', '_SinDis')]

METHODS = [('PID', 'OfflineILC_multiSin%s_verify.mat', 'e_track_pid'),
           ('Koopman-RIC', 'Koopman_RICComp_multiSin%s_verify.mat', 'e_track'),
           ('lin-invHyste + RIC', 'lin_invHyste_RIC_multiSin%s_verify.mat',
            'e_track'),
           ('prediction-only', 'Koopman_preComp_multiSin%s_verify.mat', 'e_track'),
           ('offline ILC', 'OfflineILC_multiSin%s_verify.mat', 'e_track')]


def load_err(fname, key='e_track'):
    p = os.path.join(DATA, fname)
    if not os.path.exists(p):
        return None, None
    d = loadmat(p)
    e = np.ravel(d[key]).astype(float)
    t = np.ravel(d['t']).astype(float)
    return e, t


def main():
    stats = {}
    print('reporting window: %s' % ', '.join(
        '%s t in [%.2f, %.2f] s' % (c, *(_load_win(sf))) for c, _, sf in CASES))
    head = '%-20s' % 'method'
    for c, _, _ in CASES:
        head += '%26s' % c
    print('\n' + head)
    print('%s' % ('-' * (20 + 26 * len(CASES))))
    for name, pat, key in METHODS:
        line = '%-20s' % name
        for c, _, sf in CASES:
            e, _ = load_err(pat % sf, key)
            if e is None:
                line += '%26s' % '-'
                continue
            rms = 1e9 * float(np.sqrt(np.mean(e ** 2)))
            mx = 1e9 * float(np.max(np.abs(e)))
            stats[(name, c)] = (rms, mx)
            line += '%26s' % ('%.1f / %.1f' % (rms, mx))
        print(line)
    print('\n(每格: RMS / max|e|, 单位 nm)')

    # write csv
    lines = ['method,case,rms_nm,max_nm']
    for name, _, _ in METHODS:
        for c, _, _ in CASES:
            if (name, c) in stats:
                r, m = stats[(name, c)]
                lines.append('%s,%s,%.1f,%.1f' % (name, c, r, m))
    with open(os.path.join(RES, 'stats_rms_max.csv'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved -> results/stats_rms_max.csv')


def _load_win(sf):
    e, t = load_err('OfflineILC_multiSin%s_verify.mat' % sf, 'e_track_pid')
    return (t[0], t[-1]) if e is not None else (0.0, 0.0)


if __name__ == '__main__':
    main()
