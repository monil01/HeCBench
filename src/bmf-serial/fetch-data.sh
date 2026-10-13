#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p data
expected=8f27cb404101e4765d09a73fbfa6a96e6d52476fa783d63ea76c26ed689f1b7f
if [[ -e data/MNIST.in ]]; then
  printf '%s  %s\n' "$expected" data/MNIST.in | sha256sum -c -
  exit
fi
download=$(mktemp data/MNIST.download.XXXXXXXX)
trap 'rm -f -- "$download"' EXIT
curl --fail --location --max-time 120 \
  https://raw.githubusercontent.com/Funatiq/cuBool/master/data/MNIST.in \
  --output "$download"
printf '%s  %s\n' "$expected" "$download" | sha256sum -c -
# Do not replace a file that another process created while downloading.
if [[ -e data/MNIST.in ]]; then
  printf '%s  %s\n' "$expected" data/MNIST.in | sha256sum -c -
else
  ln -- "$download" data/MNIST.in
fi
