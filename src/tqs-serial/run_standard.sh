#!/usr/bin/env bash
# One foreground original1005rep standard and every actual task/state comparison.
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 1
log="$root/.porting-state/porting_logs/tqs-serial"
mkdir -p "$log"
mkdir "$log/full.once" || { echo 'Once guard exists; never duplicate standard.'; exit 4; }
trap 'code=$?; printf "%s\n" "$code" > "$log/full_pipeline.exit"' EXIT
printf '%s\n' "$$" > "$log/full.pid"
sha256sum src/tqs-serial/.gitignore src/tqs-serial/CMakeLists.txt src/tqs-serial/Makefile src/tqs-serial/README src/tqs-serial/LICENSE src/tqs-serial/main.cpp src/tqs-serial/kernel.cpp src/tqs-serial/host_task.cpp src/tqs-serial/kernel.h src/tqs-serial/config.h src/tqs-serial/source_cpu.h src/tqs-serial/accuracy.cpp src/tqs-serial/support/task.h src/tqs-serial/support/verify.h src/tqs-serial/tests/truncated.pattern src/tqs-serial/tests/nonbinary.pattern src/tqs-serial/validate.sh src/tqs-serial/run_standard.sh src/tqs-serial/main src/tqs-serial/accuracy src/tqs-cuda/input/patternsNP100NB512FB25.txt > "$log/frozen.sha256" || exit 2
TQS_CAPTURE="$log/full.bin" make -C src/tqs-serial run > "$log/full_native.log" 2>&1
native=$?
printf '%s\n' "$native" > "$log/full_native.exit"
sha256sum "$log/full.bin" > "$log/full_capture.sha256"
if [ "$native" -ne 0 ]; then exit "$native"; fi
if ! rg -q '^Test Passed$' "$log/full_native.log" || rg -q 'Test failed' "$log/full_native.log"; then exit 3; fi
sha256sum -c "$log/frozen.sha256" > "$log/frozen_after_native.log" 2>&1 || exit 3
src/tqs-serial/accuracy src/tqs-cuda/input/patternsNP100NB512FB25.txt "$log/full.bin" > "$log/full_accuracy.log" 2>&1
accuracy=$?
printf '%s\n' "$accuracy" > "$log/full_accuracy.exit"
if [ "$accuracy" -ne 0 ]; then exit "$accuracy"; fi
if ! rg -q '^PASS: 1005 physical repetitions, 10050 batches, 3216000 actual tasks,' "$log/full_accuracy.log"; then exit 3; fi
sha256sum -c "$log/frozen.sha256" > "$log/frozen_after_accuracy.log" 2>&1 || exit 3
echo 'full original1005rep/alltasks/alllanes/sourceCPU/state/independent-math PASS' > "$log/full_validation.result"
