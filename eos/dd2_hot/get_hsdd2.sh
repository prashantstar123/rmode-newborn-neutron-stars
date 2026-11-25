#!/bin/bash
# Downloads the HS(DD2) table of Hempel & Schaffner-Bielich (2010) from stellarcollapse.org (333 MB; 465 MB unpacked), checks it
# against results/hsdd2.h5.bz2.sha256 and unpacks it to hsdd2/hsdd2.h5, the default input of build_hot_env.py (or set HSDD2_H5).
set -e; cd "$(dirname "$0")"
URL=https://stellarcollapse.org/~evanoc/Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5.bz2
mkdir -p hsdd2
[ -f hsdd2/hsdd2.h5.bz2 ] || curl -L -o hsdd2/hsdd2.h5.bz2 "$URL"
(cd hsdd2 && sha256sum -c ../results/hsdd2.h5.bz2.sha256)
bunzip2 -k -c hsdd2/hsdd2.h5.bz2 > hsdd2/hsdd2.h5
echo "hsdd2/hsdd2.h5 ready"
