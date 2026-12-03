#!/usr/bin/env python3
"""Probe of the Q_sat difference of gate A1 (ours -1053.95 vs Schneider Table II -1054.1): stencil step, evaluation density,
nucleon-mass convention (both m_n, both mean, separate) and hbar c. Opus 5.5, 2026-12-03."""
import sys, pathlib, importlib
import numpy as np
from scipy.optimize import brentq
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_apr as A


def run(tag):
    EA = lambda n, y: A.nucleons((1 - y) * n, y * n, 0.0, A.stable_phase((1 - y) * n, y * n))['H'] / n
    P = lambda n: A.nucleons(0.5 * n, 0.5 * n, 0.0, 'L')['P']
    ns = brentq(P, 0.1, 0.2, xtol=1e-15)
    c3 = [-7, 72, -338, 488, 0, -488, 338, -72, 7]
    c2 = [-9, 128, -1008, 8064, -14350, 8064, -1008, 128, -9]
    for h in (4e-3, 2e-3, 1e-3):
        d3 = sum(c * EA(ns + (j - 4) * h, 0.5) for j, c in enumerate(c3)) / (240 * h ** 3)
        d2 = sum(c * EA(ns + (j - 4) * h, 0.5) for j, c in enumerate(c2)) / (5040 * h ** 2)
        d3b = sum(c * EA(0.16 + (j - 4) * h, 0.5) for j, c in enumerate(c3)) / (240 * h ** 3)
        print(f'{tag:28s} nsat {ns:.6f} h {h:.0e}: Q(nsat) {27 * ns ** 3 * d3:.3f}  K(nsat) {9 * ns ** 2 * d2:.3f}  Q(0.160) {27 * 0.16 ** 3 * d3b:.3f}  e(nsat) {EA(ns, 0.5):.4f}')


run('separate m_n, m_p (code)')
mn, mp = A.MN, A.MP
A.MN = A.MP = mn; run('both m_n')
A.MN = A.MP = 0.5 * (mn + mp); run('both mean')
A.MN = A.MP = 938.918; A.HBARC = 197.33; run('both 938.918, hbar c 197.33')
