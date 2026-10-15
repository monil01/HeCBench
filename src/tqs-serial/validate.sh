#!/usr/bin/env bash
# Bounded diagnostics only; never launches the original default1005rep standard.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
log="$root/.porting-state/porting_logs/tqs-serial"
mkdir -p "$log"
trap 'code=$?; printf "%s\n" "$code" > "$log/bounded_gates.exit"' EXIT
make -C src/tqs-serial clean > "$log/clean.log" 2>&1
make -C src/tqs-serial main accuracy > "$log/build.log" 2>&1
src/tqs-serial/accuracy --input src/tqs-cuda/input/patternsNP100NB512FB25.txt > "$log/fixtures.log" 2>&1
TQS_CAPTURE="$log/bounded.bin" src/tqs-serial/main -f src/tqs-cuda/input/patternsNP100NB512FB25.txt -i 3 -g 2 -w 1 -r 2 -s 11 -q 4 -n 7 > "$log/bounded.log" 2>&1
src/tqs-serial/accuracy src/tqs-cuda/input/patternsNP100NB512FB25.txt "$log/bounded.bin" > "$log/bounded_accuracy.log" 2>&1
TQS_CAPTURE="$log/edge.bin" src/tqs-serial/main -f src/tqs-cuda/input/patternsNP100NB512FB25.txt -i 256 -g 3 -w 0 -r 1 -s 2 -q 5 -n 0 -k 100 > "$log/edge.log" 2>&1
src/tqs-serial/accuracy src/tqs-cuda/input/patternsNP100NB512FB25.txt "$log/edge.bin" > "$log/edge_accuracy.log" 2>&1
src/tqs-serial/main -h > "$log/help.log" 2>&1
for args in '-r 0' '-w -1' '-g 0' '-i 257' '-t 0' '-n -1' '-k 101' '-r nope' '-r 999999999999' '-s 0' '-q 0' '-i 256 -n 2147483647' '-z 1' '-f /nonexistent-tqs-input' '-f src/tqs-serial/tests/truncated.pattern' '-f src/tqs-serial/tests/nonbinary.pattern'; do
  if src/tqs-serial/main -f src/tqs-cuda/input/patternsNP100NB512FB25.txt $args >> "$log/cli.log" 2>&1; then echo "Unexpected CLI acceptance: $args"; exit 3; fi
done
echo 'CLI rejection/help cases PASS' >> "$log/cli.log"
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/tqs-serial/accuracy.cpp src/tqs-serial/kernel.cpp src/tqs-serial/host_task.cpp -o "$log/accuracy_san" > "$log/san_build.log" 2>&1
ASAN_OPTIONS=detect_leaks=1 "$log/accuracy_san" src/tqs-cuda/input/patternsNP100NB512FB25.txt "$log/bounded.bin" > "$log/san.log" 2>&1
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/tqs-serial/main.cpp src/tqs-serial/kernel.cpp src/tqs-serial/host_task.cpp -o "$log/main_san" >> "$log/san_build.log" 2>&1
TQS_CAPTURE="$log/san.bin" ASAN_OPTIONS=detect_leaks=1 "$log/main_san" -f src/tqs-cuda/input/patternsNP100NB512FB25.txt -i 3 -g 7 -w 1 -r 2 -s 11 -q 4 -n 7 > "$log/san_native.log" 2>&1
ASAN_OPTIONS=detect_leaks=1 "$log/accuracy_san" src/tqs-cuda/input/patternsNP100NB512FB25.txt "$log/san.bin" >> "$log/san.log" 2>&1
cmake -S src/tqs-serial -B "$log/cmake-build" -DCMAKE_BUILD_TYPE=Release > "$log/cmake.log" 2>&1
cmake --build "$log/cmake-build" >> "$log/cmake.log" 2>&1
ctest --test-dir "$log/cmake-build" --output-on-failure >> "$log/cmake.log" 2>&1
TQS_CAPTURE="$log/cmake.bin" "$log/cmake-build/main" -f src/tqs-cuda/input/patternsNP100NB512FB25.txt -i 3 -g 2 -w 1 -r 2 -s 11 -q 4 -n 7 > "$log/cmake_native.log" 2>&1
"$log/cmake-build/accuracy" src/tqs-cuda/input/patternsNP100NB512FB25.txt "$log/cmake.bin" > "$log/cmake_accuracy.log" 2>&1
if rg -n 'omp_get_|#pragma omp|omp_serial_stub|__syncthreads|__global__|immintrin|std::thread|#include <thread>|#include <atomic>' src/tqs-serial/*.{cpp,h} src/tqs-serial/support/*.h; then exit 3; fi
echo 'clean build/fullinput/exhaustive/source/math/host-device-tail/SAN/CMake/CLI/source-audit PASS' > "$log/bounded_gates.result"
