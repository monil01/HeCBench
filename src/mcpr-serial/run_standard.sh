#!/usr/bin/env bash
# Exactly one foreground original standard plus full actual-output validation.
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 1
log="$root/.porting-state/porting_logs/mcpr-serial"
mkdir -p "$log"
mkdir "$log/full.once" || { echo 'Once guard exists; do not duplicate original standard.'; exit 4; }
trap 'code=$?; printf "%s\n" "$code" > "$log/full_pipeline.exit"' EXIT
printf '%s\n' "$$" > "$log/full.pid"
sha256sum src/mcpr-serial/.gitignore src/mcpr-serial/CMakeLists.txt src/mcpr-serial/Makefile src/mcpr-serial/README.md src/mcpr-serial/LICENSE src/mcpr-serial/main.cpp src/mcpr-serial/kernels.h src/mcpr-serial/reference.h src/mcpr-serial/io.h src/mcpr-serial/accuracy.cpp src/mcpr-serial/validate.sh src/mcpr-serial/run_standard.sh src/mcpr-serial/tests/truncated.csv src/mcpr-serial/tests/nonfinite.csv src/mcpr-serial/tests/wrong_fields.csv src/mcpr-serial/main src/mcpr-serial/accuracy src/mcpr-cuda/alphas.csv src/mcpr-cuda/alphas.csv.bz2 > "$log/frozen.sha256" || exit 2
MCPR_CAPTURE="$log/full.bin" make -C src/mcpr-serial run > "$log/full_native.log" 2>&1
native=$?
printf '%s\n' "$native" > "$log/full_native.exit"
sha256sum "$log/full.bin" > "$log/full_capture.sha256"
if [ "$native" -ne 0 ]; then exit "$native"; fi
if [ "$(rg -c '^PASS$' "$log/full_native.log")" != 3 ] || rg -q '^FAIL$' "$log/full_native.log"; then exit 3; fi
sha256sum -c "$log/frozen.sha256" > "$log/frozen_after_native.log" 2>&1 || exit 3
src/mcpr-serial/accuracy src/mcpr-cuda/alphas.csv "$log/full.bin" > "$log/full_accuracy.log" 2>&1
accuracy=$?
printf '%s\n' "$accuracy" > "$log/full_accuracy.exit"
if [ "$accuracy" -ne 0 ]; then exit "$accuracy"; fi
if ! rg -q '^PASS: 30 physical variant calls,' "$log/full_accuracy.log"; then exit 3; fi
sha256sum -c "$log/frozen.sha256" > "$log/frozen_after_accuracy.log" 2>&1 || exit 3
echo 'full original10x3 standard and all actual source/counts/probs/math PASS' > "$log/full_validation.result"
