#!/usr/bin/env python3
"""Stream a CompOSE 3D table (eos.zip) and keep only the rows of eos.thermo and eos.compo at the comparison nodes (Opus 5.5,
2026-12-03; generalised from the streaming used for HS(DD2): every zip member is walked in order, members with a data
descriptor are handled through the end of their deflate stream, eos.compo is kept too so that uniform matter can be
identified). Nothing but the selected rows is written; the raw stream is hashed (sha256) for the record.
Nodes: the grid points nearest to T = 5, 10, 20, 30, 50 MeV, n_B = 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0 fm^-3 and
Y_q = 0.1, 0.2, 0.3, 0.4, 0.5 (a superset of the 5 x 4 x 3 nodes of the hot DD2 check).
usage: stream_compose.py URL_OF_EOS_ZIP OUTDIR      (OUTDIR holds eos.t, eos.nb, eos.yq of the same table)"""
import hashlib, json, pathlib, struct, sys, time, urllib.request, zlib
import numpy as np
URL, D = sys.argv[1], pathlib.Path(sys.argv[2])
grid = lambda f: np.loadtxt(D / f, skiprows=2)
Tg, ng, yg = grid('eos.t'), grid('eos.nb'), grid('eos.yq')
iT = {int(np.argmin(abs(Tg - t))) + 1 for t in (5.0, 10.0, 20.0, 30.0, 50.0)}
inb = {int(np.argmin(abs(ng - n))) + 1 for n in (0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)}
iy = {int(np.argmin(abs(yg - y))) + 1 for y in (0.1, 0.2, 0.3, 0.4, 0.5)}
print('nodes: i_T', sorted(iT), 'i_nb', sorted(inb), 'i_yq', sorted(iy), flush=True)
t0 = time.time()
r = urllib.request.urlopen(urllib.request.Request(URL, headers={'User-Agent': 'literature-check/1.0'}), timeout=180)
H = hashlib.sha256()
nread = 0


def more(n=1 << 20):
    global nread
    c = r.read(n)
    H.update(c); nread += len(c)
    return c


buf = b''
stats = {}
keep = {'eos.thermo': D / 'eos.thermo.sel', 'eos.compo': D / 'eos.compo.sel'}
while True:
    while len(buf) < 30:
        c = more(65536)
        if not c:
            break
        buf += c
    if len(buf) < 4 or struct.unpack('<I', buf[:4])[0] != 0x04034b50:
        print('end of local file headers (signature', hex(struct.unpack('<I', buf[:4])[0]) if len(buf) >= 4 else None, ')', flush=True)
        break
    sig, ver, flag, comp, mt, md, crc, csz, usz, nl, el = struct.unpack('<IHHHHHIIIHH', buf[:30])
    while len(buf) < 30 + nl + el:
        buf += more(65536)
    name = buf[30:30 + nl].decode()
    base = name.split('/')[-1]
    buf = buf[30 + nl + el:]
    print(f'member {name}: compression {comp}, flags {flag}, compressed size {csz}', flush=True)
    sel = keep.get(base)
    out = open(sel, 'w') if sel else None
    nrow = got = 0
    first, rest = True, b''

    def lines_of(txt):
        global nrow, got, first, rest
        txt = rest + txt
        ls = txt.split(b'\n'); rest = ls.pop()
        for ln in ls:
            if out is None:
                continue
            if first and base == 'eos.thermo':
                out.write(ln.decode() + '\n'); first = False; continue
            first = False
            a = ln.split()
            if len(a) < 3:
                continue
            nrow += 1
            if int(a[0]) in iT and int(a[1]) in inb and int(a[2]) in iy:
                out.write(ln.decode() + '\n'); got += 1
    if comp == 8:
        dec = zlib.decompressobj(-15)
        while True:
            if buf:
                lines_of(dec.decompress(buf))
                buf = b''
            if dec.eof:
                buf = dec.unused_data
                break
            c = more()
            if not c:
                raise SystemExit('stream ended inside a member')
            buf = c
    elif comp == 0:
        assert not (flag & 8), 'stored member with data descriptor'
        while len(buf) < csz:
            buf += more()
        lines_of(buf[:csz]); buf = buf[csz:]
    else:
        raise SystemExit(f'compression {comp} not handled')
    if rest and out is not None:
        lines_of(b'\n')
    if flag & 8:                                 # data descriptor: optional signature, crc, sizes (zip64 not expected)
        while len(buf) < 16:
            buf += more(65536)
        buf = buf[16:] if struct.unpack('<I', buf[:4])[0] == 0x08074b50 else buf[12:]
    if out is not None:
        out.close()
        stats[base] = dict(rows=nrow, selected=got)
        print(f'  kept {got} of {nrow} rows', flush=True)
while more():
    pass
rec = dict(url=URL, bytes=nread, sha256=H.hexdigest(), seconds=round(time.time() - t0, 1), members=stats,
           nodes=dict(i_T=sorted(iT), i_nb=sorted(inb), i_yq=sorted(iy)))
json.dump(rec, open(D / 'stream_record.json', 'w'), indent=1)
print(json.dumps(rec), flush=True)
