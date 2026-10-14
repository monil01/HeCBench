#!/bin/sh
# Exact original benchmark DVC object; never substitute or overwrite bad data.
set -eu
cmp_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cmp_archive="$cmp_dir/data.tar.bz"
cmp_url=https://hecbench-geekdude.s3.amazonaws.com/files/md5/44/b6078bb3963eed7c5c9909bba035c0
if [ ! -f "$cmp_archive" ]; then
  cmp_tmp=$(mktemp "$cmp_dir/.download.XXXXXX")
  curl -fLsS --retry 2 "$cmp_url" -o "$cmp_tmp"
  printf '%s  %s\n' 44b6078bb3963eed7c5c9909bba035c0 "$cmp_tmp" | md5sum -c -
  mv "$cmp_tmp" "$cmp_archive"
fi
printf '%s  %s\n' 44b6078bb3963eed7c5c9909bba035c0 "$cmp_archive" | md5sum -c -
test "$(wc -c < "$cmp_archive")" -eq 81442890
if [ ! -f "$cmp_dir/data/simple-synthetic.su" ]; then
  tar -xjf "$cmp_archive" -C "$cmp_dir" data/simple-synthetic.su
fi
printf '%s  %s\n' 0e852fb518468e6cee290aba05ceae05c9045097c58b603034486810a17c2d6e "$cmp_dir/data/simple-synthetic.su" | sha256sum -c -
echo 'Original CMP archive authenticated against checked-in DVC pointer.'
