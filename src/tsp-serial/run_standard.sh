#!/usr/bin/env bash
# One foreground standard plus full actual-output comparison, never backgrounded.
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 1
log="$root/.porting-state/porting_logs/tsp-serial"
mkdir "$log/full.once" || { echo 'Standard once guard exists; inspect checkpoint, do not duplicate.'; exit 4; }
trap 'status=$?; printf "%s\n" "$status" > "$log/full_pipeline.exit"' EXIT
printf '%s\n' "$$" > "$log/full.pid"
sha256sum src/tsp-serial/tests/truncated.tsp src/tsp-serial/tests/nonfinite.tsp src/tsp-serial/tests/badlabel.tsp > "$log/frozen_fixtures.sha256"
sha256sum src/tsp-serial/main.cpp src/tsp-serial/solver.h src/tsp-serial/accuracy.cpp src/tsp-serial/Makefile src/tsp-serial/CMakeLists.txt src/tsp-serial/validate.sh src/tsp-serial/run_standard.sh src/tsp-serial/README.md src/tsp-serial/.gitignore src/tsp-serial/main src/tsp-serial/accuracy src/tsp-cuda/d493.tsp > "$log/frozen.sha256"
TSP_CAPTURE="$log/full.bin" make -C src/tsp-serial run > "$log/full_native.log" 2>&1
native=$?
printf '%s\n' "$native" > "$log/full_native.exit"
sha256sum "$log/full.bin" > "$log/full_capture.sha256"
if [ "$native" -ne 0 ]; then exit "$native"; fi
if ! rg -q '^PASS$' "$log/full_native.log" || rg -q '^FAIL$' "$log/full_native.log"; then
  echo 'native verdict failure' > "$log/full_validation.result"; exit 3
fi
sha256sum -c "$log/frozen.sha256" > "$log/frozen_after_native.log" 2>&1 || exit 3
src/tsp-serial/accuracy src/tsp-cuda/d493.tsp "$log/full.bin" > "$log/full_accuracy.log" 2>&1
accuracy=$?
printf '%s\n' "$accuracy" > "$log/full_accuracy.exit"
sha256sum -c "$log/frozen.sha256" > "$log/frozen_after_accuracy.log" 2>&1 || exit 3
sha256sum -c "$log/frozen_fixtures.sha256" >> "$log/frozen_after_accuracy.log" 2>&1 || exit 3
if [ "$accuracy" -ne 0 ]; then exit "$accuracy"; fi
echo 'full original standard and all actual-output source/math PASS' > "$log/full_validation.result"
