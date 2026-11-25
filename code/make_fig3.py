#!/usr/bin/env python3
"""Figure 3: the frequency residual Delta f_GW = (Re kappa - kappa_s) nu of the truncated slow-rotation expansion, in the panel
layout of Figures 1-2. Dashed lines and open symbols: kappa_s = kappa0 + kappa2 eta; solid lines and filled symbols: kappa_s + kappa4 eta^2
where kappa4 is determined (uncertainty at most 30 % of its magnitude); bars = nu E_tot. (d) shows APR4 at 1.4 and 1.6 Msun (the 1.8 Msun
star has no determined kappa4 and the 2.0 Msun star no slow-rotation coefficients, Table 2).
Coefficients: kappa0 and kappa2 as stored for the fits (data/slow_rotation.json) and the kappa4 readout of the saved fit families
(data/kappa4_fit_families.json, code/kappa.py). Writes FIG_OUT/fig3.{png,pdf} and fig3_data.csv."""
import json, re, csv, os, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
os.environ.setdefault('FIG_OUT', str(pathlib.Path(__file__).resolve().parents[1] / 'figs'))
import display_common as dc
HERE = pathlib.Path(__file__).resolve().parent
import kappa
LINTHRESH = 1e-2
YTOP = 10.0   # top of the vertical axis = YTOP x the largest plotted value
MS, CAP, ELW, LW, MSCALE = 1.8, 0.8, 0.55, 0.8, 1.8
HOTC = dc.load('frequency_rows_hot_18')
HMC = dc.load('frequency_rows_hot_mass')
APC = dc.load('frequency_rows_apr4')
HOTSEQ = ['HOTS1', 'HOTS2', 'HOTS3'] + [f'HOTS{s}M{m}' for m in ('14', '16', '20') for s in '123']
APSEQ = ['APR4M14', 'APR4M16']
CAT = {**dc.CAT, **{k: HOTC['sequences'][k] for k in HOTSEQ[:3]}, **{k: HMC['sequences'][k] for k in HOTSEQ[3:]},
       **{k: APC['sequences'][k] for k in APSEQ}}
LEDGER = dc.LEDGER + HOTC['exclusion_ledger'] + HMC['exclusion_ledger'] + APC['exclusion_ledger']
# spin range: the common rule of Figures 1-2
_MAP = {**dc.MAP, **{k: v for k, v in dc.load('growth_ratio_hot_18')['sequences'].items() if k in HOTSEQ[:3]},
        **dc.load('growth_ratio_hot_mass')['sequences'], **dc.load('growth_ratio_apr4')['sequences']}
_CAT = {**CAT, **{k: APC['sequences'][k] for k in ('APR4M18', 'APR4M20')}}
_nus = [r['f_spin_Hz_table'] for st in _CAT for r in _CAT[st]['rows'] if r['real_frequency_eligible']] + [n['nu_Hz'] for st in _MAP for n in _MAP[st]['conventions']['rest_mass']['nodes']]
XLIM = (min(_nus) - 0.04 * (max(_nus) - min(_nus)), max(_nus) + 0.04 * (max(_nus) - min(_nus)))
assert abs(XLIM[0] - 62.89) < 0.01 and abs(XLIM[1] - 1311.23) < 0.01, XLIM
# coefficients: slow-rotation kappa0, kappa2 (as stored for the fits) and the kappa4 readout (determined values only)
COEF = {}
for st in list(dc.SEQUENCES) + HOTSEQ + APSEQ:
    k0, k2 = kappa.SLOW[st]['kappa0'], kappa.SLOW[st]['kappa2_stored']; q = kappa.kappa4(st); det = q is not None and q['determined']
    COEF[st] = dict(k0=k0, k2=k2, k4=q['value'] if det else None)


def fgaps(st):
    return sorted(float(e['label']) for e in LEDGER if e['sequence'] == st and e['excluded_from'] in dc.FREQ_GAPS)


def residuals(st):
    c = COEF[st]; out = []
    for r in sorted(CAT[st]['rows'], key=lambda r: r['f_spin_Hz_table']):
        nu, e, k = r['f_spin_Hz_table'], r['eta_unrounded'], r['kappa']
        d2 = (k - c['k0'] - c['k2'] * e) * nu
        d4 = None if c['k4'] is None else d2 - c['k4'] * e * e * nu
        out.append(dict(label=r['label'], nu=nu, eta=e, elig=r['real_frequency_eligible'], d2=d2, d4=d4, bar=nu * r['E_tot']))
    return out


SNAPLAB = {'1': 'S1: $s=1$, $Y_L=0.4$', '2': 'S2: $s=2$, $Y_L=0.2$', '3': 'S3: $s=2$, $Y_\\nu=0$'}   # as Figures 1-2
SNAPMK = {'1': 'v', '2': 'X', '3': 'P'}
SNAPCOL = {'1': '#c51b7d', '2': '#000000', '3': '#17becf'}
MCOL = {'14': 'C0', '16': 'C1', '18': 'C2', '20': 'C3'}
PANELS = list(dc.PANELS) + [
    ('(d) APR4', [('APR4M14', '1.4', 'p', MCOL['14']), ('APR4M16', '1.6', 'p', MCOL['16'])]),
    ('(e) hot newborn star,\ncools into DD2 $1.8\\,M_\\odot$', [(f'HOTS{s}', SNAPLAB[s], SNAPMK[s], SNAPCOL[s]) for s in '123']),
    ('(f) hot newborn stars,\ncool into DD2 1.4/1.6/2.0 $M_\\odot$', [(f'HOTS{s}M{m}', None, SNAPMK[s], MCOL[m]) for m in ('14', '16', '20') for s in '123']),
]
RES = {st: residuals(st) for t, mem in PANELS for st, *_ in mem}
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7})
fig, axs = plt.subplots(2, 3, figsize=(7.1, 5.2), sharey=True, sharex=True)
axs = axs.ravel(); vals = []
for ax, (title, members) in zip(axs, PANELS):
    for st, lab, mk, col in members:
        for key, ls, face in (('d2', '--', 'white'), ('d4', '-', col)):
            if key == 'd4' and COEF[st]['k4'] is None:
                continue
            for run in dc.runs(RES[st], lambda r: float(r['label']), lambda r: r['elig'], fgaps(st)):
                x = [r['nu'] for r in run]; y = [r[key] for r in run]; b = [r['bar'] for r in run]
                ax.errorbar(x, y, yerr=b, fmt=mk, ls=ls, ms=MS, lw=LW, mfc=face, mec=col, color=col, elinewidth=ELW, capsize=CAP)
                vals += [a - c for a, c in zip(y, b)] + [a + c for a, c in zip(y, b)]
    ax.axhline(0.0, color='k', lw=0.8)
    for x, _ in dc.NAMED:
        ax.axvline(x, color='gray', ls=':', lw=0.8)
    ax.set_yscale('symlog', linthresh=LINTHRESH, linscale=0.6); ax.set_xlim(*XLIM)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.tick_params(which='both', direction='in', top=True, right=True); ax.grid(alpha=0.3, which='major')
for i in (0, 1, 3):
    axs[i].legend(handles=[Line2D([], [], marker=m, color=c, ls='', ms=MS * MSCALE, label=l + r' $M_\odot$') for _, l, m, c in PANELS[i][1]],
                  frameon=False, loc='lower right', handlelength=1.0, labelspacing=0.25, borderaxespad=0.3)
style = [Line2D([], [], color='k', ls='--', marker='o', mfc='white', ms=MS * MSCALE, lw=LW, label=r'$\kappa_0+\kappa_2\eta$'),
         Line2D([], [], color='k', ls='-', marker='o', ms=MS * MSCALE, lw=LW, label=r'$+\,\kappa_4\eta^2$')]
axs[2].add_artist(axs[2].legend(handles=style, frameon=False, loc='lower right', handlelength=2.2, labelspacing=0.25, borderaxespad=0.3))
axs[2].legend(handles=[Line2D([], [], marker=m, color=c, ls='', ms=MS * MSCALE, label=l) for _, l, m, c in dc.PANELS[2][1]], frameon=False,
              loc='upper left', handlelength=1.0, labelspacing=0.25, borderaxespad=0.3)
axs[4].legend(handles=[Line2D([], [], marker=m, color=c, ls='', ms=MS * MSCALE, label=l) for _, l, m, c in PANELS[4][1]],
              frameon=False, loc='lower right', handlelength=1.0, labelspacing=0.25, borderaxespad=0.3, fontsize=6.5)   # top: spin labels
hand = [Line2D([], [], color=MCOL[m], lw=LW, label=f'{l} $M_\\odot$') for m, l in (('14', '1.4'), ('16', '1.6'), ('20', '2.0'))] + \
       [Line2D([], [], color='k', marker=SNAPMK[s], ms=MS * MSCALE, ls='', label=f'S{s}') for s in '123']
axs[5].legend(handles=hand, frameon=False, loc='lower right', ncol=2, handlelength=1.5, labelspacing=0.25, columnspacing=0.6,
              borderaxespad=0.3, fontsize=6.5)
for ax in axs[3:]:
    ax.set_xlabel(r'spin frequency $\nu$ [Hz]')
for ax in (axs[0], axs[3]):
    ax.set_ylabel(r'$\Delta f_{\rm GW} = f_{\rm formula} - f_{\rm full}$ [Hz]')
lo, hi = min(vals), max(vals)
ylo, yhi = min(-LINTHRESH, 1.5 * lo), YTOP * hi   # room for the spin labels above the hot curves of (e), (f)
axs[0].set_ylim(ylo, yhi); assert all(ylo < v < yhi for v in vals)
fig.canvas.draw()
for ax in axs:
    for x, lab in dc.NAMED:
        ax.text(x, yhi / 1.6, lab, rotation=90, va='top', ha='right', fontsize=6, color='gray')
fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.5)
fig.canvas.draw(); _rend = fig.canvas.get_renderer(); _pt = fig.dpi / 72; _need = (0.5 * MS + 2.0) * _pt; _worst = 1e9
for ax in axs:   # every spin label stays >= 2 pt clear of every curve, marker and bar
    segs = [ax.transData.transform(ln.get_xydata()) for ln in ax.lines if ln.get_transform() == ax.transData and len(ln.get_xydata())]
    segs += [ax.transData.transform(sg) for c in ax.collections for sg in c.get_segments() if len(sg)]
    for t in ax.texts:
        bb = t.get_window_extent(_rend)
        for sg in segs:
            pts = [sg[0]] if len(sg) == 1 else [a + f * (b - a) for a, b in zip(sg[:-1], sg[1:]) for f in np.linspace(0, 1, 41)]
            for x, y in pts:
                d = (max(bb.x0 - x, 0, x - bb.x1) ** 2 + max(bb.y0 - y, 0, y - bb.y1) ** 2) ** 0.5; _worst = min(_worst, d / _pt)
assert _worst * _pt >= _need, f'spin label within {_worst:.2f} pt of a curve'
print(f'spin labels: closest curve {_worst:.2f} pt (need >= {_need / _pt:.2f} pt)')
for ext in ('png', 'pdf'):
    fig.savefig(dc.OUT / f'fig3.{ext}', dpi=300)
with open(dc.OUT / 'fig3_data.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['sequence', 'row_eta', 'spin_Hz', 'real_frequency_eligible', 'dfGW_kappa2_Hz', 'dfGW_kappa4_Hz', 'nu_Etot_Hz'])
    for st in dict.fromkeys(st for t, mem in PANELS for st, *_ in mem):     # each sequence once (DD2 N 1.8 is in (b) and (c))
            for r in RES[st]:
                w.writerow([st, r['label'], f"{r['nu']:.4f}", r['elig'], f"{r['d2']:.6g}", '' if r['d4'] is None else f"{r['d4']:.6g}", f"{r['bar']:.3g}"])
print(f'written fig3 to {dc.OUT}; spin range {XLIM[0]:.2f}-{XLIM[1]:.2f} Hz; y range {ylo:.3g} .. {yhi:.3g} Hz')
for t, mem in PANELS:
    for st, *_ in mem:
        el = [r for r in RES[st] if r['elig']]; n716 = [r for r in el if abs(r['nu'] - 716.3556) < 1e-3]
        neg2 = sum(r['d2'] < 0 for r in el); neg4 = sum(r['d4'] is not None and r['d4'] < 0 for r in el)
        top = max(el, key=lambda r: r['nu'])
        s716 = (f"716 Hz {n716[0]['d2']:+.2f} / " + ('-' if n716[0]['d4'] is None else f"{n716[0]['d4']:+.2f}")) if n716 else '716 Hz not reached'
        print(f"{st:9s} plotted {len(el):2d} | negative k2 {neg2} k4 {neg4} | {s716} | top {top['nu']:.0f} Hz {top['d2']:+.1f} / " +
              ('-' if top['d4'] is None else f"{top['d4']:+.1f}"))
