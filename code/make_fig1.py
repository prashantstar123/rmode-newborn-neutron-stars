#!/usr/bin/env python3
"""Figure 1: the ratio F = tau_GW / tau_LOM98 of the full-GR growth time to the LOM98 estimate against the spin frequency.
(a) RMF-NL, (b) DD2 nucleonic, (c) DD2 N, NY and NYDelta at M0 = 1.8 Msun, (d) APR4, (e) hot newborn DD2 stars S1-S3 that cool into the
cold 1.8 Msun star, (f) hot stars that cool into the cold 1.4, 1.6 and 2.0 Msun stars (same baryon mass).
Markers and bars: rest-mass density, interval [F/(1+e), F/(1-e)] with e = Eim_tot, the relative uncertainty of Im kappa; thin dashed
lines: energy density. Guide lines never cross an excluded or absent point. Colour = mass; marker = EOS or hot stage. In (e) and (f) the
cold star is a thin line with open squares (rest-mass density only; its full curve with bars is in (b)).
Inputs: data/growth_ratio_*.json and data/frequency_rows_*.json. Writes FIG_OUT/fig1.{png,pdf} and fig1_data.csv."""
import json, csv, os, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter, FuncFormatter
os.environ.setdefault('FIG_OUT', str(pathlib.Path(__file__).resolve().parents[1] / 'figs'))
import display_common as dc
HERE = pathlib.Path(__file__).resolve().parent
HOT = dc.load('growth_ratio_hot_18')['sequences']
HOTC = dc.load('frequency_rows_hot_18')
HM = dc.load('growth_ratio_hot_mass')['sequences']
HMC = dc.load('frequency_rows_hot_mass')
AP = dc.load('growth_ratio_apr4')['sequences']
APC = dc.load('frequency_rows_apr4')
HOTSEQ = ['HOTS1', 'HOTS2', 'HOTS3'] + [f'HOTS{s}M{m}' for m in ('14', '16', '20') for s in '123']
APSEQ = [f'APR4M{m}' for m in ('14', '16', '18', '20')]
SEQ = {**dc.MAP, **{k: HOT[k] for k in HOTSEQ[:3]}, **{k: HM[k] for k in HOTSEQ[3:]}, **{k: AP[k] for k in APSEQ}}
CAT = {**dc.CAT, **{k: HOTC['sequences'][k] for k in HOTSEQ[:3]}, **{k: HMC['sequences'][k] for k in HOTSEQ[3:]},
       **{k: APC['sequences'][k] for k in APSEQ}}
assert len(SEQ) == len(CAT) == 10 + 12 + 4 and set(AP) == set(APSEQ)
LEDGER = dc.LEDGER + HOTC['exclusion_ledger'] + HMC['exclusion_ledger'] + APC['exclusion_ledger']
assert {e['excluded_from'] for e in LEDGER} <= set(dc.GROWTH_GAPS)
SNAPLAB = {'1': 'S1: $s=1$, $Y_L=0.4$', '2': 'S2: $s=2$, $Y_L=0.2$', '3': 'S3: $s=2$, $Y_\\nu=0$'}
SNAPMK = {'1': 'v', '2': 'X', '3': 'P'}
SNAPCOL = {'1': '#c51b7d', '2': '#000000', '3': '#17becf'}     # (e) only; validated with the green cold reference (CVD worst dE 12.8)
MCOL = {'14': 'C0', '16': 'C1', '18': 'C2', '20': 'C3'}
COLD = {'14': 'DD2N14', '16': 'DD2N16', '18': 'DD2N', '20': 'DD2N20'}
APMK = 'p'
MS, MSR, CAP, ELW, LW, LWD, LWR, MSCALE = 1.8, 2.0, 0.8, 0.55, 0.8, 0.6, 0.6, 1.8   # legend symbols x1.8
# member = (sequence, legend label or None, marker, colour, kind); kind 'main' = Figure 1 style, 'ref' = cold reference
PANELS = [(t, [(st, lab, mk, col, 'main') for st, lab, mk, col in mem]) for t, mem in dc.PANELS] + [
    ('(d) APR4', [(f'APR4M{m}', l, APMK, MCOL[m], 'main') for m, l in (('14', '1.4'), ('16', '1.6'), ('18', '1.8'), ('20', '2.0'))]),
    ('(e) hot newborn star,\ncools into DD2 $1.8\\,M_\\odot$',
     [(COLD['18'], 'cold', 's', MCOL['18'], 'ref')] + [(f'HOTS{s}', SNAPLAB[s], SNAPMK[s], SNAPCOL[s], 'main') for s in '123']),
    ('(f) hot newborn stars,\ncool into DD2 1.4/1.6/2.0 $M_\\odot$',
     [(COLD[m], None, 's', MCOL[m], 'ref') for m in ('14', '16', '20')] +
     [(f'HOTS{s}M{m}', None, SNAPMK[s], MCOL[m], 'main') for m in ('14', '16', '20') for s in '123']),
]
SHOWN = [st for t, mem in PANELS for st, *_ in mem]
assert set(SHOWN) == set(SEQ)


def gaps(st):
    return sorted({float(e['label']) for e in LEDGER if e['sequence'] == st and e['excluded_from'] in dc.GROWTH_GAPS}
                  | {float(e['label']) for e in SEQ[st]['excluded_inside_range']})


def pieces(st):
    S = SEQ[st]
    pairs = list(zip(S['conventions']['rest_mass']['nodes'], S['conventions']['energy_density']['nodes']))
    assert all(a['label'] == b['label'] for a, b in pairs)
    return [([a for a, _ in run], [b for _, b in run]) for run in dc.runs(pairs, lambda p: float(p[0]['label']), lambda p: True, gaps(st))]


# common spin range: display_common rule over every displayed sequence (cold + hot + APR4)
_nus = [r['f_spin_Hz_table'] for st in SEQ for r in CAT[st]['rows'] if r['real_frequency_eligible']]
_nus += [n['nu_Hz'] for st in SEQ for n in SEQ[st]['conventions']['rest_mass']['nodes']]
_lo, _hi = min(_nus), max(_nus)
XLIM = (_lo - 0.04 * (_hi - _lo), _hi + 0.04 * (_hi - _lo))

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7})
fig, axs = plt.subplots(2, 3, figsize=(7.1, 5.2), sharey='row', sharex=True)
axs = axs.ravel()
for ax, (title, members) in zip(axs, PANELS):
    for st, lab, mk, col, kind in members:
        for k, (r, e) in enumerate(pieces(st)):
            nu = [n['nu_Hz'] for n in r]; F = [n['F'] for n in r]
            assert all(n['Eim_tot'] < 1 for n in r), st
            if kind == 'ref':
                ax.plot(nu, F, mk + '-', ms=MSR, lw=LWR, mew=0.5, mfc='white', color=col, zorder=1.5, label=lab if k == 0 else None)
                continue
            lo = [n['F'] - n['F'] / (1 + n['Eim_tot']) for n in r]; hi = [n['F'] / (1 - n['Eim_tot']) - n['F'] for n in r]
            ax.errorbar(nu, F, yerr=[lo, hi], fmt=mk + '-', ms=MS, lw=LW, elinewidth=ELW, capsize=CAP, color=col,
                        label=(lab + (r' $M_\odot$' if lab[0].isdigit() else '')) if (k == 0 and lab) else None)
            ax.plot(nu, [n['F'] for n in e], '--', lw=LWD, color=col, alpha=0.6)
    ax.axhline(1.0, color='k', lw=0.8)
    for x, lab in dc.NAMED:
        ax.axvline(x, color='gray', ls=':', lw=0.8)
    ax.set_yscale('log'); ax.set_xlim(*XLIM)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both', direction='in', top=True, right=True); ax.grid(alpha=0.3)
# meaning of F > 1 and F < 1, in the empty corners of (a)
_dx = 0.02 * (XLIM[1] - XLIM[0])     # short labels, clear of every curve, bar and legend
axs[0].text(XLIM[1] - _dx, 1.2, 'LOM98\noverestimates', fontsize=5.5, color='0.4', va='center', ha='right', linespacing=1.0)
axs[0].text(XLIM[0] + _dx, 0.62, 'LOM98\nunderestimates', fontsize=5.5, color='0.4', va='center', ha='left', linespacing=1.0)
for ax in axs[:4]:
    ax.legend(frameon=False, loc='upper right', handlelength=1.6, labelspacing=0.25, borderaxespad=0.3, markerscale=MSCALE)
axs[4].legend(frameon=False, loc='lower left', handlelength=1.6, labelspacing=0.25, borderaxespad=0.3, fontsize=6.5, markerscale=MSCALE)
hand = [Line2D([], [], color=MCOL[m], lw=LW, label=f'{l} $M_\\odot$') for m, l in (('14', '1.4'), ('16', '1.6'), ('20', '2.0'))] + \
       [Line2D([], [], color='0.4', marker='s', ms=MSR * MSCALE, mew=0.5, mfc='white', lw=LWR, label='cold')] + \
       [Line2D([], [], color='k', marker=SNAPMK[s], ms=MS * MSCALE, lw=LW, label=f'S{s}') for s in '123']
axs[5].legend(handles=hand, frameon=False, loc='lower left', ncol=2, handlelength=1.5, labelspacing=0.25, columnspacing=0.6,
              borderaxespad=0.3, fontsize=6.5)
for ax in axs[3:]:
    ax.set_xlabel(r'spin frequency $\nu$ [Hz]')
for ax in (axs[0], axs[3]):
    ax.set_ylabel(r'$F = \tau_{\rm GW} / \tau_{\rm LOM98}$')
axs[0].yaxis.set_major_locator(LogLocator(base=10, subs=(0.5, 1.0, 2.0, 5.0)))          # top row
axs[3].yaxis.set_major_locator(LogLocator(base=10, subs=(0.6, 0.8, 1.0, 1.5, 2.0)))     # bottom row: narrower range, more labels
for a in (axs[0], axs[3]):
    a.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}')); a.yaxis.set_minor_formatter(NullFormatter())
YR = []
for row in (0, 1):
    vals = []
    for title, members in PANELS[3 * row: 3 * row + 3]:
        for st, lab, mk, col, kind in members:
            for nr, ne in zip(SEQ[st]['conventions']['rest_mass']['nodes'], SEQ[st]['conventions']['energy_density']['nodes']):
                vals += [nr['F']] if kind == 'ref' else [nr['F'] / (1 + nr['Eim_tot']), nr['F'] / (1 - nr['Eim_tot']), ne['F']]
    lo, hi = min(vals) / 1.12, max(vals) * 1.12
    axs[3 * row].set_ylim(lo, hi); YR.append((round(lo, 4), round(hi, 4)))
    assert all(lo < v < hi for v in vals)
assert all(XLIM[0] < v < XLIM[1] for v in _nus)
fig.canvas.draw()
for ax in axs:
    y1 = ax.get_ylim()[1]
    for x, lab in dc.NAMED:
        ax.text(x, y1, lab, rotation=90, va='top', ha='right', fontsize=6, color='gray')
fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.5)
for ext in ('png', 'pdf'):
    fig.savefig(dc.OUT / f'fig1.{ext}', dpi=300)
with open(dc.OUT / 'fig1_data.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['panel', 'sequence', 'drawn_as', 'row', 'spin_Hz', 'F_rest', 'F_rest_lo', 'F_rest_hi', 'Eim_tot', 'F_energy'])
    for title, members in PANELS:
        for st, lab, mk, col, kind in members:
            for nr, ne in zip(SEQ[st]['conventions']['rest_mass']['nodes'], SEQ[st]['conventions']['energy_density']['nodes']):
                w.writerow([title[:3], st, 'cold reference (rest mass only)' if kind == 'ref' else 'main', nr['label'], f"{nr['nu_Hz']:.4f}",
                            f"{nr['F']:.5f}", f"{nr['F'] / (1 + nr['Eim_tot']):.5f}", f"{nr['F'] / (1 - nr['Eim_tot']):.5f}",
                            f"{nr['Eim_tot']:.5f}", f"{ne['F']:.5f}"])
print('written', dc.OUT / 'fig1.png', '| spin range', [round(v, 2) for v in XLIM], '(cold-only XLIM', [round(v, 2) for v in dc.XLIM],
      ') | y ranges top/bottom', YR, '| pieces', {st: len(pieces(st)) for st in SEQ if len(pieces(st)) > 1})
