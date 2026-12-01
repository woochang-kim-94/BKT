#!/bin/bash
# Download the reference data of the regression suite: monolayer WSe2 with
# spin-orbit on a 3x3x1 k-grid (Quantum ESPRESSO wavefunctions, the sparse
# screening file, BerkeleyGW's bsemat.h5 / kernel.h5 / eigenvalues.dat, and
# golden copies of BKT's own outputs). About 170 MB.
#
#   tests/fetch_refdata.sh [destination directory, default: .]
#   export BKT_REFDATA=<destination>/bkt-refdata
set -e
TAG=${BKT_REFDATA_TAG:-v0.1.0}
NAME=bkt-refdata-wse2-3x3.tar.gz
URL=https://github.com/woochang-kim-94/BKT/releases/download/$TAG/$NAME
SHA256=4f25e42fd376b225c468de198bb526c4f6aec44fac3ae399ae9345fa99064bcb
D=${1:-.}
mkdir -p "$D"
curl -L --fail -o "$D/$NAME" "$URL"
echo "$SHA256  $D/$NAME" | sha256sum -c -
tar -xzf "$D/$NAME" -C "$D"
( cd "$D/bkt-refdata" && sha256sum --quiet -c MANIFEST.sha256 )
echo "export BKT_REFDATA=$(cd "$D/bkt-refdata" && pwd)"
