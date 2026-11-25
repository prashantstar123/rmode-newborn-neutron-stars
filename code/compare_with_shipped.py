"""Compares the freshly generated figs/ and tables/ with a copy of the shipped files (default directory: shipped/).
CSV and TeX files: line by line (the shipped tables/table1.tex and table2.tex are the rows printed in the paper).
PNG: pixel by pixel. PDF: size only (matplotlib PDFs carry a creation date).
Exit code 0 when every CSV and TeX file is identical. PNG pixels can differ with another matplotlib or FreeType version; such a
difference is reported but does not fail the check, since the plotted numbers are compared through the CSV files."""
import os, sys
import numpy as np

REF = sys.argv[1] if len(sys.argv) > 1 else 'shipped'


def main():
    ok, png_ok, rows = True, True, []
    for top in ('figs', 'tables'):
        for root, _, files in os.walk(os.path.join(REF, top)):
            for f in sorted(files):
                ref = os.path.join(root, f); new = os.path.relpath(ref, REF)
                if not os.path.exists(new):
                    rows.append((new, 'MISSING')); ok = False; continue
                if f.endswith(('.csv', '.tex', '.txt')):
                    la, lb = open(ref).read().splitlines(), open(new).read().splitlines()
                    nd = sum(x != y for x, y in zip(la, lb)) + abs(len(la) - len(lb)); ok &= nd == 0
                    rows.append((new, f'identical ({len(la)} lines)' if nd == 0 else f'{nd} line(s) differ'))
                elif f.endswith('.png'):
                    import matplotlib.image as mpimg
                    a, b = mpimg.imread(ref), mpimg.imread(new)
                    same = a.shape == b.shape and np.array_equal(a, b); png_ok &= same
                    rows.append((new, 'pixel-identical' if same else 'pixels differ (font rendering; the data are checked in the CSV files)'))
                elif f.endswith('.pdf'):
                    rows.append((new, f'size {os.path.getsize(ref)} vs {os.path.getsize(new)} bytes'))
    w = max(len(r[0]) for r in rows)
    for name, verdict in rows:
        print(f'{name:{w}s}  {verdict}')
    print(('ALL AGREE' if png_ok else 'ALL DATA AND TABLES AGREE (some PNG pixels differ)') if ok else 'DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
