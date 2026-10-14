#!/bin/bash
# Authentic source dataset only; existing mismatching data are never overwritten.
set -euo pipefail
snicit_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
snicit_data="$snicit_dir/dataset/beyond"
snicit_commit=0ce20079674a3c6903c0d1bebedce07df8cbcc5c
mkdir -p "$snicit_data/CIFAR-10"
for snicit_name in cifar-input.txt cifar-label.bin; do
    if [[ "$snicit_name" == cifar-input.txt ]]; then
        snicit_blob=13a6ef9e7559ea6ffdada6a5d3e37f7bf7180f85
    else
        snicit_blob=e3f3b4653f18f27ada1558cabc3352a3ed1b25cc
    fi
    snicit_target="$snicit_data/CIFAR-10/$snicit_name"
    if [[ -e "$snicit_target" ]]; then
        [[ "$(git hash-object -- "$snicit_target")" == "$snicit_blob" ]] || {
            echo "ERROR: existing $snicit_target does not match original data" >&2; exit 1;
        }
    else
        snicit_tmp="$(mktemp "$snicit_data/CIFAR-10/.download.XXXXXX")"
        curl -fLsS --retry 2 "https://raw.githubusercontent.com/IDEA-CUHK/SNICIT/$snicit_commit/dataset/beyond/CIFAR-10/$snicit_name" -o "$snicit_tmp"
        [[ "$(git hash-object -- "$snicit_tmp")" == "$snicit_blob" ]] || {
            echo "ERROR: original blob hash mismatch; retained $snicit_tmp" >&2; exit 1;
        }
        mv -- "$snicit_tmp" "$snicit_target"
    fi
done
for snicit_name in MNIST networks; do
    if [[ ! -e "$snicit_data/$snicit_name" ]]; then
        ln -s "../../../snicit-cuda/dataset/beyond/$snicit_name" "$snicit_data/$snicit_name"
    fi
done
echo "Authentic D features/labels verified; original MNIST and models linked read-only."
