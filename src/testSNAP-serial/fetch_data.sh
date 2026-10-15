#!/bin/sh
# Exact original testSNAP-omp DVC object. Writes only this owned directory.
set -eu
cd "$(dirname "$0")"
mkdir -p data
if ! test -f refdata.tar.gz; then
  curl --fail --location --retry 2 \
    https://hecbench-geekdude.s3.amazonaws.com/files/md5/a1/658855b569a2ba8ae42d1b677c182e \
    --output refdata.tar.gz
fi
printf '%s\n' 'a1658855b569a2ba8ae42d1b677c182e  refdata.tar.gz' | md5sum -c -
test "$(wc -c < refdata.tar.gz)" -eq 2873476
# Explicit members only; never extract paths supplied by an untrusted archive.
tar -xzf refdata.tar.gz -C data -- \
  refdata_2J14_W.h refdata_2J2_W.h refdata_2J4_W.h refdata_2J8_W.h
