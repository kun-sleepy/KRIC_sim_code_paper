# -*- coding: utf-8 -*-
"""Run the whole study: data -> model -> six-tone (clean / random / periodic)
-> summary.

Only the multi-frequency mixed-sine experiment is part of this pipeline.
Single-tone scripts were moved to archive/single_tone/ and are not used by
the manuscript.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')

STEPS = [
    'data_collect.py',
    'Koopman_ident.py',
    'lin_invHyste_ident.py',
    'Koopman_RICComp_multiSin_verify.py',
    'Koopman_preComp_multiSin_verify.py',
    'lin_invHyste_RIC_multiSin_verify.py',
    'OfflineILC_multiSin_verify.py',
    'Koopman_RICComp_multiSin_dis_verify.py',
    'Koopman_preComp_multiSin_dis_verify.py',
    'lin_invHyste_RIC_multiSin_dis_verify.py',
    'OfflineILC_multiSin_dis_verify.py',
    'Koopman_RICComp_multiSin_SinDis_verify.py',
    'Koopman_preComp_multiSin_SinDis_verify.py',
    'lin_invHyste_RIC_multiSin_SinDis_verify.py',
    'OfflineILC_multiSin_SinDis_verify.py',
    'make_summary.py',
    'calc_stats.py',
]

t0 = time.time()
for s in STEPS:
    log = os.path.join(HERE, 'results', 'run_' + s.replace('.py', '.log'))
    print('--- %s' % s, flush=True)
    with open(log, 'w', encoding='utf-8') as f:
        r = subprocess.run([PY, '-u', s], cwd=HERE, env=ENV,
                           stdout=f, stderr=subprocess.STDOUT)
    print('    exit %d   (%.0f s)' % (r.returncode, time.time() - t0), flush=True)
    if r.returncode != 0:
        print('    see %s' % log)
        break
