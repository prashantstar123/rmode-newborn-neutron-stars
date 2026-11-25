#!/usr/bin/env python3
"""Hot snapshot tables with one bookkeeping join (Opus 5.5, 2026-11-06), as for the RMF-NL table: the core row nearest n_B = 0.11518896 fm^-3 (the muon onset of the
cold DD2 N table, so the hot and cold meshes have their join at the same baryon density) is declared an event of species
'none', direction 'dummy'. Rows are unchanged; only the segmentation differs. At finite temperature no species has an onset
(muons are thermally present everywhere), so without it the background builder has no internal shell boundary.
Public copy: the original also loaded the result with the table reader of the mode code as a check; that check is left out.
usage: make_dummyjoin_hot.py NAME [NAME ...]   reads tables/NAME.npz, writes tables/NAME_dj.npz"""
import sys, json, hashlib, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
N_DUMMY = 0.11518896477783219
for name in sys.argv[1:]:
    z = np.load(HERE / 'tables' / f'{name}.npz', allow_pickle=True)
    i0 = int(z['i_core_start']); nb = z['nb_fm3']
    i = i0 + int(np.argmin(np.abs(nb[i0:] - N_DUMMY)))
    meta = dict(json.loads(str(z['meta_json'])), name=name + '_dj', note='hot snapshot rows unchanged; one bookkeeping join at a table row (no physical event)')
    meta['events'] = [dict(species='none', direction='dummy', nB=float(nb[i]), P=float(z['p_mev'][i]), eps=float(z['eps_mev'][i]))]
    out = HERE / 'tables' / f'{name}_dj.npz'
    d = {k: z[k] for k in z.files if not k.startswith('join_') and k != 'meta_json'}
    np.savez(out, **d, join_species=np.array(['none']), join_direction=np.array(['dummy']), join_nb_fm3=np.array([float(nb[i])]),
             join_p_mev=np.array([float(z['p_mev'][i])]), join_eps_mev=np.array([float(z['eps_mev'][i])]), meta_json=json.dumps(meta))
    print(f"{name}: join at row {i} (n_B {nb[i]:.6f} fm^-3, P {z['p_mev'][i]:.6f} MeV fm^-3); sha256 {hashlib.sha256(open(out, 'rb').read()).hexdigest()[:16]}")
