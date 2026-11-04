#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .data
recover() {
  local name=$1 digest=$2 bytes=$3
  local archive=".data/$name"
  if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 2 "https://hecbench-geekdude.s3.amazonaws.com/files/md5/${digest:0:2}/${digest:2}" -o "$archive"
  fi
  [[ $(stat -c %s "$archive") == "$bytes" ]]
  echo "$digest  $archive" | md5sum -c -
  tar -tzf "$archive"
}
recover HIV1-NL43.tar.gz 670d08f7244957c65b53fba03a11d82e 4910
recover data_tables.tar.gz 6f4e61c747d87f9db9ede78c3ffb74a2 1574971
# Extract only authenticated original archives, exclusively into owned .data.
[[ -f .data/HIV1-NL43.seq ]] || tar -xzf .data/HIV1-NL43.tar.gz -C .data
[[ -d .data/data_tables ]] || tar -xzf .data/data_tables.tar.gz -C .data
sha256sum .data/HIV1-NL43.seq .data/*.tar.gz
