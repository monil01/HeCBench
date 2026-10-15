#!/usr/bin/env bash
# Bounded checks only: never launches the full original n*M workload.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
log="$root/.porting-state/porting_logs/mcpr-serial"
mkdir -p "$log"
trap 'code=$?; printf "%s\n" "$code" > "$log/bounded_gates.exit"' EXIT
make -C src/mcpr-serial clean > "$log/clean.log" 2>&1
make -C src/mcpr-serial main accuracy > "$log/build.log" 2>&1
src/mcpr-serial/accuracy --inputs src/mcpr-cuda/alphas.csv > "$log/bounded_accuracy.log" 2>&1
for args in '' 'src/mcpr-cuda/alphas.csv 0' 'src/mcpr-cuda/alphas.csv -1' 'src/mcpr-cuda/alphas.csv nope' 'src/mcpr-cuda/alphas.csv 9999999999999' '/nonexistent-mcpr-input 1' 'src/mcpr-serial/tests/truncated.csv 1' 'src/mcpr-serial/tests/nonfinite.csv 1' 'src/mcpr-serial/tests/wrong_fields.csv 1'; do
  if src/mcpr-serial/main $args >> "$log/cli.log" 2>&1; then echo "Unexpected CLI acceptance: $args"; exit 3; fi
done
echo 'CLI rejection cases PASS' >> "$log/cli.log"
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/mcpr-serial/accuracy.cpp -o "$log/accuracy_san" > "$log/san_build.log" 2>&1
ASAN_OPTIONS=detect_leaks=1 "$log/accuracy_san" --inputs src/mcpr-cuda/alphas.csv > "$log/san.log" 2>&1
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/mcpr-serial/main.cpp -o "$log/main_san" >> "$log/san_build.log" 2>&1
if ASAN_OPTIONS=detect_leaks=1 "$log/main_san" src/mcpr-serial/tests/truncated.csv 1 > "$log/san_cli.log" 2>&1; then exit 3; fi
if rg -q 'ERROR: AddressSanitizer|runtime error:|LeakSanitizer' "$log/san.log" "$log/san_cli.log"; then exit 3; fi
cmake -S src/mcpr-serial -B "$log/cmake-build" -DCMAKE_BUILD_TYPE=Release > "$log/cmake.log" 2>&1
cmake --build "$log/cmake-build" >> "$log/cmake.log" 2>&1
ctest --test-dir "$log/cmake-build" --output-on-failure >> "$log/cmake.log" 2>&1
"$log/cmake-build/accuracy" --inputs src/mcpr-cuda/alphas.csv > "$log/cmake_inputs.log" 2>&1
if rg -n 'omp_get_|#pragma omp|omp_serial_stub|__syncthreads|__global__|immintrin|std::thread' src/mcpr-serial/*.{cpp,h}; then exit 3; fi
echo 'clean build/source/math/all-input/RNG/SAN/CMake/CLI/source-audit PASS' > "$log/bounded_gates.result"
