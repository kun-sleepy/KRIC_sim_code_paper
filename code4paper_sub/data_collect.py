# -*- coding: utf-8 -*-
"""data_collect.py -- step 1: run the identification trajectories and save data.

Runs 5 closed-loop segments (1 / 5 / 11 / 15 / 20 Hz) with the
reference perturbed by 20 um LP-white dither (breaks the r/y collinearity of
closed-loop data).  Saves (r_app, y_true, r_clean) to DATA_DIR/koopman_data.npz.

Run:  python data_collect.py
"""
import sys
import time
import numpy as np

sys.path.insert(0, '.')
import config
from koopman_ric_core import collect_seg, FS

FREQS = (1.0, 5.0, 11.0, 15.0, 20.0)


def main():
    t0 = time.time()
    n = int(2.5 * FS)
    r_app = np.zeros((len(FREQS), n))
    y = np.zeros((len(FREQS), n))
    r_clean = np.zeros((len(FREQS), n))
    for i, f in enumerate(FREQS):
        ra, yy = collect_seg(f)
        r_app[i] = ra
        y[i] = yy
        t = np.arange(n) / FS
        r_clean[i] = config.amp_for_freq(f) * np.sin(2 * np.pi * f * t)
        print('segment %4.1f Hz collected' % (f))
    path = config.DATA_DIR + '/koopman_data.npz'
    np.savez(path, freqs=np.array(FREQS), r_app=r_app, y=y, r_clean=r_clean,
             fs=FS)
    print('saved -> %s  (shape %s) in %.1f s'
          % (path, str(r_app.shape), time.time() - t0))


if __name__ == '__main__':
    main()
