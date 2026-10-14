#!/usr/bin/env bash
# Recover the full original GraphLab Netflix training set from DaCapo.
set -euo pipefail
data_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
archive_sha=85be64d2901581dc0435b44178707a0666c47d867fba7470e06dcbd89ffcce4a
source_sha=aeb7dc31f868a4167c97ba24a10425e415fae0ba01134ce9f1ef6c0e695b9582
binary_sha=b57681905eb6b0cd03e10b7579a4bfb7820ccb9e6ce35173eaedd93423df2c74
target="$data_dir/netflix_train.bin"
if [[ -e "$target" ]]; then
    printf '%s  %s\n' "$binary_sha" "$target" | sha256sum -c -
    exit 0
fi
fetch_tmp=$(mktemp -d "$data_dir/.fetch-netflix.XXXXXXXX")
cleanup() {
    rm -f -- "$fetch_tmp/graphchi-data.zip" "$fetch_tmp/netflix_mm" \
        "$fetch_tmp/netflix_mm.bin" "$fetch_tmp/transform"
    rmdir -- "$fetch_tmp"
}
trap cleanup EXIT
if [[ $# -eq 1 ]]; then
    archive=$1
elif [[ $# -eq 0 ]]; then
    archive="$fetch_tmp/graphchi-data.zip"
    curl -fL --retry 2 --connect-timeout 30 \
        https://download.dacapobench.org/chopin/data/graphchi-data.zip -o "$archive"
else
    printf 'Usage: bash %s [existing-graphchi-data.zip]\n' "$0" >&2
    exit 2
fi
printf '%s  %s\n' "$archive_sha" "$archive" | sha256sum -c -
# Extract only the exact member; exclude all trimmed workloads and shards.
unzip -p "$archive" netflix_mm > "$fetch_tmp/netflix_mm"
printf '%s  %s\n' "$source_sha" "$fetch_tmp/netflix_mm" | sha256sum -c -
"${CXX:-g++}" -O2 "$data_dir/transform.cpp" -o "$fetch_tmp/transform"
"$fetch_tmp/transform" "$fetch_tmp/netflix_mm"
[[ $(wc -c < "$fetch_tmp/netflix_mm.bin") -eq 1188865344 ]]
printf '%s  %s\n' "$binary_sha" "$fetch_tmp/netflix_mm.bin" | sha256sum -c -
# Do not overwrite a target created concurrently by another worker.
ln -- "$fetch_tmp/netflix_mm.bin" "$target"
