#!/bin/sh
# Exact archive linked by ../logan-cuda/README; no generated replacement.
set -eu
cd "$(dirname "$0")"
archive=$(mktemp inputs/logan-standard-archive.XXXXXX)
trap 'rm -f "$archive"' EXIT HUP INT TERM
curl -L --fail --retry 2 -o "$archive" \
  'https://drive.usercontent.google.com/download?id=1XSmrQZXUqXW3i1KUfAbyvBNpLkoCvf79&export=download&confirm=t'
printf '%s  %s\n' 'dd3e55867ceb454c5e2ca1264c70dc7ce71c7d95c9a96243c9f83dd4b5984fb5' "$archive" | sha256sum -c -
tar -xzf "$archive" -C inputs 100k.txt
printf '%s  %s\n' 'e3f9850c4600de7cacd9df457f8f0de12bf363636a2b2552616d8c5bd8824179' inputs/100k.txt | sha256sum -c -
