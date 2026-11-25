"""Tables 1 and 2 of the paper, computed from data/.

Table 1: at the spin nu = 716.3556 Hz, the ratio F of the full-GR growth time to the LOM98 estimate with the rest-mass density
(rho = m_u n) and with the energy density (eps/c^2), and the amplitude damping rate D_crit = 1/tau_GW that balances the GW driving.
Every sequence that reaches this spin has a growth node exactly there. Intervals: F in [F/(1+e), F/(1-e)] and D_crit (1 -+ e), with
e = Eim_tot, the relative uncertainty of Im kappa.
Table 2: M0 and R0 of the nonrotating star (reference of the growth data), the Kepler frequency f_K at fixed baryon number (frequency
rows), kappa0 and kappa2 from the slow-rotation calculation (data/slow_rotation.json) and kappa4 from the fits (code/kappa.py).
Rounding, half up from the decimal value: M0 and R0 to two decimals, f_K to an integer, kappa0 to five decimals, kappa2 to the decimal
of the second significant digit of its uncertainty but not beyond the digits of its record (the uncertainty then takes the same
decimals where that leaves it unchanged), kappa4 and its uncertainty to four decimals. Dots mark values that are not determined.
Writes ../tables/table1.tex and table2.tex (the table rows between \\startdata and \\enddata, as printed in the paper) and
tables.csv (the unrounded values)."""
import csv, json, pathlib
from decimal import Decimal, ROUND_HALF_UP
import kappa
HERE = pathlib.Path(__file__).resolve().parent; DATA = HERE.parent / 'data'; OUT = HERE.parent / 'tables'
OUT.mkdir(exist_ok=True)
GROUPS = ('cold_rmfnl_dd2_18', 'cold_dd2n_mass', 'apr4', 'hot_18', 'hot_mass')
GROWTH, ROWS = {}, {}
for g in GROUPS:
    GROWTH.update(json.load(open(DATA / f'growth_ratio_{g}.json'))['sequences'])
    ROWS.update(json.load(open(DATA / f'frequency_rows_{g}.json'))['sequences'])
NU = 716.3556
COLD = [('M1p4', 'RMF-NL'), ('M1p6', 'RMF-NL'), ('M1p8', 'RMF-NL'), ('M2p0', 'RMF-NL'), ('DD2N14', 'DD2 (N)'), ('DD2N16', 'DD2 (N)'),
        ('DD2N', 'DD2 (N)'), ('DD2N20', 'DD2 (N)'), ('DD2NYRL', 'DD2 (NY)'), ('DD2NYDRL', 'DD2 (NY$\\Delta$)'),
        ('APR4M14', 'APR4'), ('APR4M16', 'APR4'), ('APR4M18', 'APR4'), ('APR4M20', 'APR4')]
HOTSEQ = lambda s, m: f'HOTS{s}' if m == '18' else f'HOTS{s}M{m}'
HOT2 = [(HOTSEQ(s, m), f'S{s} ({m[0]}.{m[1]})') for m in ('14', '16', '18', '20') for s in '123']   # Table 2: all twelve hot stars
HOT1 = [x for x in HOT2 if x[1].endswith(('(1.8)', '(2.0)'))]                                       # Table 1: those reaching 716 Hz
SIDE = '\\sidehead{Hot newborn DD2 stars}'


def fix(x, nd):
    """x (float or decimal string) rounded half up to nd decimals"""
    return str(Decimal(x if isinstance(x, str) else repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def sig2(e):
    """two significant digits, plain decimals"""
    d = Decimal(repr(float(e)))
    return format(d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP), 'f')


ndec = lambda s: len(s.split('.')[1]) if '.' in s else 0


def body(rows):
    """table rows joined as in AASTeX: '\\\\' after every row except the last; the sub-heading line has none"""
    out = []
    for i, r in enumerate(rows):
        last = i == len(rows) - 1
        out.append(r if (r == SIDE or last) else r + ' \\\\')
    return '\n'.join(out) + '\n'


csvrows = []
# ------------------------------------------------------------------ Table 1
asym = lambda c, lo, hi: f"${c:.3f}^{{+{hi - c:.3f}}}_{{-{c - lo:.3f}}}$"
t1 = []
for st, lab in COLD + [(None, None)] + HOT1:
    if st is None:
        t1.append(SIDE); continue
    S = GROWTH[st]
    nr = [n for n in S['conventions']['rest_mass']['nodes'] if abs(n['nu_Hz'] - NU) < 1e-6]
    ne = [n for n in S['conventions']['energy_density']['nodes'] if abs(n['nu_Hz'] - NU) < 1e-6]
    assert len(nr) == len(ne) == 1 and nr[0]['label'] == ne[0]['label'], st
    nr, ne = nr[0], ne[0]; e, D = nr['Eim_tot'], nr['D_crit_s_inv']
    assert e < 1 and abs(ne['Eim_tot'] - e) < 1e-12 and abs(ne['D_crit_s_inv'] / D - 1) < 1e-9, st
    Fr, Fe = nr['F'], ne['F']
    t1.append(f"{lab} & {S['reference']['M0']:.2f} & {asym(Fr, Fr / (1 + e), Fr / (1 - e))} & {asym(Fe, Fe / (1 + e), Fe / (1 - e))} & "
              f"${1e3 * D:.2f} \\pm {1e3 * D * e:.2f}$")
    csvrows.append(dict(table=1, sequence=st, label=lab, M0=S['reference']['M0'], spin_Hz=nr['nu_Hz'], F_rest=Fr, F_rest_lo=Fr / (1 + e),
                        F_rest_hi=Fr / (1 - e), F_energy=Fe, F_energy_lo=Fe / (1 + e), F_energy_hi=Fe / (1 - e), e=e, Dcrit_s_inv=D))
(OUT / 'table1.tex').write_text(body(t1))
# ------------------------------------------------------------------ Table 2
t2 = []
for st, lab in COLD + [(None, None)] + HOT2:
    if st is None:
        t2.append(SIDE); continue
    ref, fk = GROWTH[st]['reference'], ROWS[st]['fK_Hz']
    sl = kappa.SLOW.get(st)
    if sl:
        k0c = fix(sl['kappa0'], 5)
        s2 = sig2(sl['kappa2_err']); d = min(ndec(s2), ndec(sl['kappa2']))
        if d < ndec(s2) and Decimal(fix(s2, d)) == Decimal(s2):
            s2 = fix(s2, d)
        k2c = f"${fix(sl['kappa2'], d)} \\pm {s2}$"
    else:
        k0c = k2c = '\\nodata'
    q = kappa.kappa4(st)
    k4c = f"${fix(q['value'], 4)} \\pm {fix(q['error'], 4)}$" if q and q['determined'] else '\\nodata'
    t2.append(f"{lab} & {fix(ref['M0'], 2)} & {fix(ref['R0_km'], 2)} & {fix(fk, 0)} & {k0c} & {k2c} & {k4c}")
    csvrows.append(dict(table=2, sequence=st, label=lab, M0=ref['M0'], R0_km=ref['R0_km'], fK_Hz=fk,
                        kappa0=sl['kappa0'] if sl else '', kappa0_err=sl['kappa0_err'] if sl else '', kappa2=sl['kappa2'] if sl else '',
                        kappa2_err=sl['kappa2_err'] if sl else '', kappa4=q['value'] if q else '', kappa4_err=q['error'] if q else '',
                        kappa4_determined=(q['determined'] if q else '')))
(OUT / 'table2.tex').write_text(body(t2))
keys = ['table', 'sequence', 'label', 'M0', 'R0_km', 'fK_Hz', 'kappa0', 'kappa0_err', 'kappa2', 'kappa2_err', 'kappa4', 'kappa4_err',
        'kappa4_determined', 'spin_Hz', 'F_rest', 'F_rest_lo', 'F_rest_hi', 'F_energy', 'F_energy_lo', 'F_energy_hi', 'e', 'Dcrit_s_inv']
with open(OUT / 'tables.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader()
    for r in csvrows:
        w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
print(f'written {OUT / "table1.tex"} ({len(t1) - 1} rows) and {OUT / "table2.tex"} ({len(t2) - 1} rows), tables.csv')
