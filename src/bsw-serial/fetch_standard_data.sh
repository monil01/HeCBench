#!/usr/bin/env bash
# Exact public object identified by .dvc/config and bsw-cuda/*.dvc.
set -euo pipefail
cd "$(dirname "$0")"
archive=test-data.tar.gz
expected=7824d0601311f608b8982692a97681fd
url=https://hecbench-geekdude.s3.amazonaws.com/files/md5/78/24d0601311f608b8982692a97681fd
if [ ! -f "$archive" ]; then
    curl -fL --connect-timeout 10 --max-time 120 -o "$archive" "$url"
fi
printf '%s  %s\n' "$expected" "$archive" | md5sum -c -
# Known archive contains exactly one directory and these three regular files.
# Reject unexpected paths or link entries before extraction into owned data.
tar -tzf "$archive" | while IFS= read -r entry; do
    case "$entry" in
        test-data/|test-data/protein-reference.fasta|test-data/protein-query.fasta|test-data/result_aa) ;;
        *) printf 'Unexpected archive entry: %s\n' "$entry" >&2; exit 1 ;;
    esac
done
tar -tvzf "$archive" | awk 'substr($0,1,1)!="d" && substr($0,1,1)!="-" {bad=1} END{exit bad}'
tar -xzf "$archive" --no-same-owner --no-same-permissions
