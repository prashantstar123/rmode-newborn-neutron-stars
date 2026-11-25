#!/usr/bin/env python3
"""Figure 2: the gravitational-wave frequency of the r-mode in the inertial frame, f_GW / nu = 2 - Re kappa, against the spin
frequency, in the panel layout of Figure 1 (same sequences, colours, symbols and spin range).
Real-frequency-eligible rows; bars = E_tot (smaller than the symbols, checked at the end); horizontal line at the Newtonian value 4/3;
guide lines never cross a frequency-relevant excluded or absent point. One common linear y range for all panels, with a 6 % pad.
Inputs: data/frequency_rows_*.json and data/growth_ratio_*.json (spin range). Writes FIG_OUT/fig2.{png,pdf} and fig2_data.csv."""
import json, csv, os, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator
os.environ.setdefault('FIG_OUT', str(pathlib.Path(__file__).resolve().parents[1] / 'figs'))
import display_common as dc
HERE = pathlib.Path(__file__).resolve().parent
HOTC = dc.load('frequency_rows_hot_18')
HMC = dc.load('frequency_rows_hot_mass')
APC = dc.load('frequency_rows_apr4')
HOTSEQ = ['HOTS1', 'HOTS2', 'HOTS3'] + [f'HOTS{s}M{m}' for m in ('14', '16', '20') for s in '123']
APSEQ = [f'APR4M{m}' for m in ('14', '16', '18', '20')]
CAT = {**dc.CAT, **{k: HOTC['sequences'][k] for k in HOTSEQ[:3]}, **{k: HMC['sequences'][k] for k in HOTSEQ[3:]},
       **{k: APC['sequences'][k] for k in APSEQ}}
assert len(CAT) == 10 + 12 + 4
LEDGER = dc.LEDGER + HOTC['exclusion_ledger'] + HMC['exclusion_ledger'] + APC['exclusion_ledger']
assert {e['excluded_from'] for e in LEDGER} <= set(dc.GROWTH_GAPS)
SNAPLAB = {'1': 'S1: $s=1$, $Y_L=0.4$', '2': 'S2: $s=2$, $Y_L=0.2$', '3': 'S3: $s=2$, $Y_\\nu=0$'}
SNAPMK = {'1': 'v', '2': 'X', '3': 'P'}
SNAPCOL = {'1': '#c51b7d', '2': '#000000', '3': '#17becf'}
MCOL = {'14': 'C0', '16': 'C1', '18': 'C2', '20': 'C3'}
COLD = {'14': 'DD2N14', '16': 'DD2N16', '18': 'DD2N', '20': 'DD2N20'}
APMK = 'p'
MS, MSR, CAP, ELW, LW, LWR, MSCALE = 2.0, 2.0, 0.8, 0.55, 0.8, 0.6, 1.8      # Figure 1 sizes, except MS = 2.0, so that the largest
# plotted E_tot (1.84e-3) stays inside the symbol radius (checked at the end)
PANELS = [(t, [(st, lab, mk, col, 'main') for st, lab, mk, col in mem]) for t, mem in dc.PANELS] + [
    ('(d) APR4', [(f'APR4M{m}', l, APMK, MCOL[m], 'main') for m, l in (('14', '1.4'), ('16', '1.6'), ('18', '1.8'), ('20', '2.0'))]),
    ('(e) hot newborn star,\ncools into DD2 $1.8\\,M_\\odot$',
     [(COLD['18'], 'cold', 's', MCOL['18'], 'ref')] + [(f'HOTS{s}', SNAPLAB[s], SNAPMK[s], SNAPCOL[s], 'main') for s in '123']),
    ('(f) hot newborn stars,\ncool into DD2 1.4/1.6/2.0 $M_\\odot$',
     [(COLD[m], None, 's', MCOL[m], 'ref') for m in ('14', '16', '20')] +
     [(f'HOTS{s}M{m}', None, SNAPMK[s], MCOL[m], 'main') for m in ('14', '16', '20') for s in '123']),
]
assert {st for t, mem in PANELS for st, *_ in mem} == set(CAT)


def fgaps(st):
    return sorted(float(e['label']) for e in LEDGER if e['sequence'] == st and e['excluded_from'] in dc.FREQ_GAPS)


def pieces(st):
    rows = sorted(CAT[st]['rows'], key=lambda r: r['f_spin_Hz_table'])
    return dc.runs(rows, lambda r: float(r['label']), lambda r: r['real_frequency_eligible'], fgaps(st))


# spin range: the Figure 1 rule (growth nodes + real-frequency rows of every displayed sequence)
MAPS = {**dc.MAP, **dc.load('growth_ratio_hot_18')['sequences'], **dc.load('growth_ratio_hot_mass')['sequences'],
        **dc.load('growth_ratio_apr4')['sequences']}
_nus = [r['f_spin_Hz_table'] for st in CAT for r in CAT[st]['rows'] if r['real_frequency_eligible']]
_nus += [n['nu_Hz'] for st in CAT for n in MAPS[st]['conventions']['rest_mass']['nodes']]
_lo, _hi = min(_nus), max(_nus)
XLIM = (_lo - 0.04 * (_hi - _lo), _hi + 0.04 * (_hi - _lo))

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7})
fig, axs = plt.subplots(2, 3, figsize=(7.1, 5.2), sharey=True, sharex=True)
axs = axs.ravel()
vals = []
for ax, (title, members) in zip(axs, PANELS):
    for st, lab, mk, col, kind in members:
        for k, pc in enumerate(pieces(st)):
            nu = [r['f_spin_Hz_table'] for r in pc]; y = [r['f_GW_Hz'] / r['f_spin_Hz_table'] for r in pc]; e = [r['E_tot'] for r in pc]
            for r, yy in zip(pc, y):
                assert abs(yy - (2 - r['kappa'])) < 1e-9, (st, r['label'])      # f_GW / nu = 2 - Re kappa
            if kind == 'ref':
                ax.plot(nu, y, mk + '-', ms=MSR, lw=LWR, mew=0.5, mfc='white', color=col, zorder=1.5, label=lab if k == 0 else None)
                vals += y
                continue
            ax.errorbar(nu, y, yerr=e, fmt=mk + '-', ms=MS, lw=LW, elinewidth=ELW, capsize=CAP, color=col,
                        label=(lab + (r' $M_\odot$' if lab[0].isdigit() else '')) if (k == 0 and lab) else None)
            vals += [a - b for a, b in zip(y, e)] + [a + b for a, b in zip(y, e)]
    for x, lab in dc.NAMED:
        ax.axvline(x, color='gray', ls=':', lw=0.8)
    ax.set_title(title, fontsize=8.5, pad=3); ax.set_xlim(*XLIM)
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both', direction='in', top=True, right=True); ax.grid(alpha=0.3)
for ax in (axs[0], axs[1], axs[2], axs[4]):
    ax.legend(frameon=False, loc='upper right', handlelength=1.6, labelspacing=0.25, borderaxespad=0.3, markerscale=MSCALE,
              fontsize=7 if ax is not axs[4] else 6.5)
# (d): upper right would cover the end of the APR4 2.0 curve (880-988 Hz near the top); the region left of 435 Hz between the bottom
# spin labels and the APR4 1.4 curve is empty
axs[3].legend(frameon=True, framealpha=1, edgecolor='none', loc='lower left', bbox_to_anchor=(0.0, 0.2),   # white box over the 4/3 line
              handlelength=1.6, labelspacing=0.25, borderaxespad=0.3,
              markerscale=MSCALE)
hand = [Line2D([], [], color=MCOL[m], lw=LW, label=f'{l} $M_\\odot$') for m, l in (('14', '1.4'), ('16', '1.6'), ('20', '2.0'))] + \
       [Line2D([], [], color='0.4', marker='s', ms=MSR * MSCALE, mew=0.5, mfc='white', lw=LWR, label='cold')] + \
       [Line2D([], [], color='k', marker=SNAPMK[s], ms=MS * MSCALE, lw=LW, label=f'S{s}') for s in '123']
axs[5].legend(handles=hand, frameon=False, loc='upper right', ncol=2, handlelength=1.5, labelspacing=0.25, columnspacing=0.6,
              borderaxespad=0.3, fontsize=6.5)
for ax in axs[3:]:
    ax.set_xlabel(r'spin frequency $\nu$ [Hz]')
for ax in (axs[0], axs[3]):
    ax.set_ylabel(r'$f_{\rm GW}/\nu = 2 - {\rm Re}\,\kappa$')
lo, hi = min(vals), max(vals); pad = 0.06 * (hi - lo)
axs[0].set_ylim(lo - pad, hi + pad); assert all(lo - pad < v < hi + pad for v in vals)
assert lo - pad < 4 / 3 < hi + pad
for ax in axs:
    ax.axhline(4 / 3, color='k', lw=0.8, zorder=0.5)   # Newtonian l = m = 2 value
assert all(XLIM[0] < v < XLIM[1] for v in _nus)
fig.canvas.draw()
for ax in axs:
    y0 = ax.get_ylim()[0]
    for x, lab in dc.NAMED:
        ax.text(x, y0 + 0.004, lab, rotation=90, va='bottom', ha='right', fontsize=6, color='gray')
fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.5)
for ext in ('png', 'pdf'):
    fig.savefig(dc.OUT / f'fig2.{ext}', dpi=300)
with open(dc.OUT / 'fig2_data.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['panel', 'sequence', 'drawn_as', 'row_eta', 'spin_Hz', 'f_GW_Hz', 'fGW_over_nu', 'kappa', 'E_tot', 'real_frequency_eligible'])
    for title, members in PANELS:
        for st, lab, mk, col, kind in members:
            for r in sorted(CAT[st]['rows'], key=lambda r: r['f_spin_Hz_table']):
                w.writerow([title[:3], st, 'cold reference (no bars)' if kind == 'ref' else 'main', r['label'], f"{r['f_spin_Hz_table']:.4f}",
                            f"{r['f_GW_Hz']:.4f}", f"{r['f_GW_Hz'] / r['f_spin_Hz_table']:.7f}", f"{r['kappa']:.9f}", f"{r['E_tot']:.3e}",
                            r['real_frequency_eligible']])
print('written', dc.OUT / 'fig2.png', '| spin range', [round(v, 2) for v in XLIM], '| y range', round(lo - pad, 4), round(hi + pad, 4))
for t, mem in PANELS:
    for st, *_ , kind in mem:
        rows = [r for r in CAT[st]['rows'] if r['real_frequency_eligible']]
        yv = [r['f_GW_Hz'] / r['f_spin_Hz_table'] for r in rows]
        print(f"  {t[:3]} {st:9s} eligible {len(rows):2d}/{len(CAT[st]['rows']):2d} pieces {len(pieces(st))} f_GW/nu {min(yv):.4f}..{max(yv):.4f}"
              f" max E_tot {max(r['E_tot'] for r in rows):.2e}")
# check for the caption: every plotted bar (+- E_tot) vs the symbol radius MS/2 at the printed size
_h = axs[0].get_window_extent().height * 72 / fig.dpi; _dpp = (axs[0].get_ylim()[1] - axs[0].get_ylim()[0]) / _h
_emax = max(r['E_tot'] for t, mem in PANELS for st, l, m, c, kind in mem if kind == 'main' for pc in pieces(st) for r in pc)
print(f'axes height {_h:.1f} pt; symbol radius {MS / 2 * _dpp:.2e} in f_GW/nu; largest plotted E_tot {_emax:.2e} -> bars '
      + ('inside the symbols' if _emax < MS / 2 * _dpp else 'VISIBLE beyond the symbols'))
