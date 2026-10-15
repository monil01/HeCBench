#!/bin/sh
# Recover the authentic source DVC object ONLY into this owned ignored folder.
set -eu
cd "$(dirname "$0")"
if test ! -f data.tar.gz;then
  curl -fL --retry 2 https://hecbench-geekdude.s3.amazonaws.com/files/md5/36/c4cec49b8fc9aeaacf7243d74f3ac0 -o data.tar.gz
fi
printf '%s\n' '36c4cec49b8fc9aeaacf7243d74f3ac0  data.tar.gz' | md5sum -c -
test "$(wc -c < data.tar.gz)" -eq 1489083
# Exact checked-in content hash verified before archive extraction.
tar -xzf data.tar.gz
