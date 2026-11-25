"""Shared definitions of Figures 1-3: the ten cold sequences, panels, colours, symbols, named spins, gap rule and common spin range.

Inputs (data/): frequency rows with their exclusion ledgers (frequency_rows_cold_*.json) and growth-time ratio nodes
(growth_ratio_cold_*.json) of the ten cold RMF-NL and DD2 sequences.
Gap rule: a guide line between two consecutive plotted points is not drawn when a ledger entry lies strictly between their eta labels
(excluded rows and absent points; no value is invented). Growth figures use the growth-relevant entries, frequency figures the
frequency-relevant ones.
Spin range: one range for every panel, from the combined range of the growth nodes and the real-frequency rows, widened by 4 %.
OUT: output folder (environment variable FIG_OUT; default ../figs)."""
import json, os, pathlib
HERE = pathlib.Path(__file__).resolve().parent; DATA = HERE.parent / 'data'


def load(name):
    """one data file of data/"""
    return json.load(open(DATA / f'{name}.json'))


_c7, _c3 = load('frequency_rows_cold_rmfnl_dd2_18'), load('frequency_rows_cold_dd2n_mass')
assert not set(_c7['sequences']) & set(_c3['sequences'])
CAT = {**_c7['sequences'], **_c3['sequences']}
LEDGER = _c7['exclusion_ledger'] + _c3['exclusion_ledger']
_m7, _m3 = load('growth_ratio_cold_rmfnl_dd2_18')['sequences'], load('growth_ratio_cold_dd2n_mass')['sequences']
assert not set(_m7) & set(_m3)
MAP = {**_m7, **_m3}
SEQUENCES = ('M1p4', 'M1p6', 'M1p8', 'M2p0', 'DD2N14', 'DD2N16', 'DD2N', 'DD2N20', 'DD2NYRL', 'DD2NYDRL')
assert set(SEQUENCES) == set(CAT) == set(MAP)
PANELS = [
    ('(a) RMF-NL', [('M1p4', '1.4', 'o', 'C0'), ('M1p6', '1.6', 'o', 'C1'), ('M1p8', '1.8', 'o', 'C2'), ('M2p0', '2.0', 'o', 'C3')]),
    ('(b) DD2, nucleonic (npe$\\mu$)', [('DD2N14', '1.4', 's', 'C0'), ('DD2N16', '1.6', 's', 'C1'), ('DD2N', '1.8', 's', 'C2'), ('DD2N20', '2.0', 's', 'C3')]),
    ('(c) DD2, $M_0 = 1.8\\,M_\\odot$', [('DD2N', 'N', 's', 'C2'), ('DD2NYRL', 'NY', 'D', 'C4'), ('DD2NYDRL', 'NY$\\Delta$', '^', 'C5')]),
]
NAMED = [(435.318, '435 Hz'), (582.14323, '582 Hz'), (716.3556, '716 Hz')]
GROWTH_GAPS = ('growth only', 'real frequency and growth', 'all (absent)')
FREQ_GAPS = ('real frequency and growth', 'all (absent)')
assert {e['excluded_from'] for e in LEDGER} <= set(GROWTH_GAPS), {e['excluded_from'] for e in LEDGER}


def gaps(st, kind):
    """eta labels of the ledger entries of sequence st relevant to 'growth' or 'freq' displays."""
    kinds = GROWTH_GAPS if kind == 'growth' else FREQ_GAPS
    return sorted(float(e['label']) for e in LEDGER if e['sequence'] == st and e['excluded_from'] in kinds)


def runs(items, eta, keep, gap_etas):
    """split spin-ordered items into runs of kept items; a run ends at an item that is not kept, or where a gap eta lies strictly
    between two consecutive kept items (no guide segment across an excluded or absent point)."""
    out, cur = [], []
    for it in items:
        if not keep(it):
            if cur:
                out.append(cur); cur = []
            continue
        if cur and any(eta(cur[-1]) < g < eta(it) for g in gap_etas):
            out.append(cur); cur = []
        cur.append(it)
    if cur:
        out.append(cur)
    return out


_nus = [r['f_spin_Hz_table'] for st in SEQUENCES for r in CAT[st]['rows'] if r['real_frequency_eligible']]
_nus += [n['nu_Hz'] for st in SEQUENCES for n in MAP[st]['conventions']['rest_mass']['nodes']]
_lo, _hi = min(_nus), max(_nus)
XLIM = (_lo - 0.04 * (_hi - _lo), _hi + 0.04 * (_hi - _lo))
OUT = pathlib.Path(os.environ.get('FIG_OUT', HERE.parent / 'figs')).resolve()
OUT.mkdir(parents=True, exist_ok=True)
