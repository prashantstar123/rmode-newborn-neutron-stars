"""r-mode frequency coefficients, Re kappa = kappa0 + kappa2 eta + kappa4 eta^2 + ..., of Table 2 and Figure 3.

SLOW: slow-rotation kappa0 and kappa2 with their uncertainties (data/slow_rotation.json). 'kappa2' is the record printed in Table 2,
a decimal string with the digits of the record; 'kappa2_stored' is the value stored for the rapid-rotation fits and used by Figure 3.
kappa4(st): readout of the saved least-squares fits of a sequence (data/kappa4_fit_families.json), as described in Appendix A.3. The
quoted kappa4 is the median over the acceptable fits. Its uncertainty adds two parts in quadrature: the larger of the formal error of
the fit closest to the median and half the spread of the fits, and the change in the kappa4 of that fit when kappa0 and kappa2 are
fixed at their slow-rotation values. When two fits are equally close to the median, the larger uncertainty is taken. kappa4 is
determined if its uncertainty is at most 30 % of its magnitude."""
import json, math, pathlib
import numpy as np
DATA = pathlib.Path(__file__).resolve().parents[1] / 'data'
SLOW = json.load(open(DATA / 'slow_rotation.json'))
FAMILIES = json.load(open(DATA / 'kappa4_fit_families.json'))


def kappa4(st):
    """median kappa4 of the acceptable fits of sequence st, its uncertainty and status; None if no fit is acceptable"""
    pool = [f for f in FAMILIES.get(st, []) if f['acceptable']]
    if not pool:
        return None
    vals = [f['kappa4'] for f in pool]
    med = float(np.median(vals)); half_spread = (max(vals) - min(vals)) / 2
    err = lambda f: math.hypot(max(f['kappa4_formal'], half_spread), abs(f['kappa4_rigid'] - f['kappa4']))
    dmin = min(abs(f['kappa4'] - med) for f in pool)
    tol = 64 * np.finfo(float).eps * max(1.0, abs(med))                 # "equally close": equal to rounding
    best = max([f for f in pool if abs(abs(f['kappa4'] - med) - dmin) <= tol], key=err)
    e = err(best)
    return dict(value=med, error=e, determined=e <= 0.3 * abs(med), n_fits=len(pool), n_terms=best['n_terms'], eta_max=best['eta_max'])
