#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p .data
archive=.data/dataset.tar.bz
input=.data/test_data/truerand_1bit.bin
if test -e "$archive"; then
  printf '%s  %s\n' 69ad908d5373a3a0732eda45b7b79577 "$archive" | md5sum -c -
else
  curl -fL --retry 2 --connect-timeout 15 \
    https://hecbench-geekdude.s3.amazonaws.com/files/md5/69/ad908d5373a3a0732eda45b7b79577 \
    -o .data/dataset.tar.bz.download
  printf '%s  %s\n' 69ad908d5373a3a0732eda45b7b79577 .data/dataset.tar.bz.download | md5sum -c -
  test "$(stat -c %s .data/dataset.tar.bz.download)" = 155139
  mv .data/dataset.tar.bz.download "$archive"
fi
test "$(stat -c %s "$archive")" = 155139
if ! test -e "$input"; then
  test "$(tar -tjf "$archive")" = $'test_data/\ntest_data/truerand_1bit.bin'
  tar -xjf "$archive" -C .data
fi
printf '%s  %s\n' f9ea8832af4c4205f518845b264465800921688fc2c4d566fbc087664aeb2313 "$input" | sha256sum -c -
test "$(stat -c %s "$input")" = 1000000
