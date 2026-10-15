#!/bin/bash

teststrings=(
"ROMEO" "JULIET"
#Test +*|
"ROMEO|JULIET" "R+" "R*" "R" "R+R*" "R*R+" "RR+" "RR*" "R+|J+" "(R|J)ULIET" "R*" 
#Test for the . wildcard
"R..EO" "R..EO|...IET" "R..*"
#Test for ranges
"[a-b]" "[q-s]" "[0-9]"
#Test for the \ sequence
"\?" "\|" "\+" "\*" "\." "\.\?\|\+\*" 
#Random tests
".*\?" "t*hi.\?"
);

# Original CUDA suite: every ordinary pattern runs twice (the first diff
# was untallied), followed by one .* pass for every authentic input file.
set -u
prog=${GREP_PROGRAM:-./main}
logdir=${GREP_LOG_DIR:-.}
mkdir -p "$logdir"
work=$(mktemp -d "$logdir/grep-suite.XXXXXX") || exit 1
trap 'rm -f "$work/actual" "$work/expected"; rmdir "$work"' EXIT
date >> "$logdir/RESULTS"
pass=1
cases=0
shopt -s nullglob
files=(./testcases/*)
if [ ${#files[@]} -ne 4 ]; then
  echo "Missing authentic four-file DVC corpus" >&2
  exit 1
fi
run_case() {
  local file=$1 pattern=$2 code
  cases=$((cases+1))
  if "$prog" -f "$file" "$pattern" > "$work/actual"; then :; else
    echo "Native error: $file $pattern" >&2; pass=0; return
  fi
  grep -E -x -- "$pattern" "$file" > "$work/expected"
  code=$?
  if [ "$code" -gt 1 ]; then echo "Oracle error" >&2; pass=0; return; fi
  if ! diff "$work/actual" "$work/expected" >> "$logdir/RESULTS"; then
    echo "Test Failed $pattern for $file" >&2; pass=0
  fi
}
for file in "${files[@]}"; do
  for pattern in "${teststrings[@]}"; do
    run_case "$file" "$pattern"
    run_case "$file" "$pattern"
  done
done
for file in "${files[@]}"; do run_case "$file" '.*'; done
if [ "$pass" -eq 1 ]; then
  echo "All tests passed: $cases exact output comparisons" | tee -a "$logdir/RESULTS"
else
  echo "FAILED: $cases comparisons" | tee -a "$logdir/RESULTS"
fi
echo "------------" >> "$logdir/RESULTS"
[ "$pass" -eq 1 ]

