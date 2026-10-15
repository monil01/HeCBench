#!/usr/bin/env bash
set -euo pipefail
bench=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
archive="$bench/data.tar.bz"
if [ ! -f "$archive" ]; then
    download=$(mktemp "$bench/.lanczos-download.XXXXXX")
    trap 'rm -f -- "$download"' EXIT
    curl --fail --location --retry 2 \
      https://hecbench-geekdude.s3.amazonaws.com/files/md5/2b/9896a988b45223138a88317fa4a7e3 \
      --output "$download"
    test "$(stat -c %s "$download")" = 23191260
    test "$(md5sum "$download" | cut -d ' ' -f1)" = 2b9896a988b45223138a88317fa4a7e3
    mv -- "$download" "$archive"
    trap - EXIT
fi
test "$(stat -c %s "$archive")" = 23191260
test "$(md5sum "$archive" | cut -d ' ' -f1)" = 2b9896a988b45223138a88317fa4a7e3
tar -xjf "$archive" -C "$bench" data/social-large-800k.txt data/gengraph.py
