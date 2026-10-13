#!/bin/sh
# README-authorized original data, verified against its exact Git blob ID.
set -eu
sa_expected_blob=1f2ae87fa0cd81ec521b4bf5c8fdf720ba109642
if test -e genome.txt; then
  test "$(git hash-object genome.txt)" = "$sa_expected_blob" || {
    echo "Existing genome.txt does not match the original source dataset" >&2
    exit 1
  }
  exit 0
fi
sa_download=$(mktemp ./sa-genome-download.XXXXXX)
trap 'rm -f "$sa_download"' EXIT HUP INT TERM
curl -fL --max-time 60 \
  https://raw.githubusercontent.com/gmzang/Parallel-Suffix-Array-on-GPU/master/dc3_gpu/genome.txt \
  -o "$sa_download"
test "$(git hash-object "$sa_download")" = "$sa_expected_blob" || {
  echo "Downloaded genome does not match the original source dataset" >&2
  exit 1
}
mv "$sa_download" genome.txt
