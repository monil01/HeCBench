#!/usr/bin/env bash
# Bounded gates only. Does not launch the original standard workload.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
log="$root/.porting-state/porting_logs/tsp-serial"
make -C src/tsp-serial main accuracy > "$log/build.log" 2>&1
src/tsp-serial/accuracy > "$log/fixtures.log" 2>&1
TSP_CAPTURE="$log/bounded.bin" src/tsp-serial/main src/tsp-cuda/d493.tsp 1 1 > "$log/bounded.log" 2>&1
src/tsp-serial/accuracy src/tsp-cuda/d493.tsp "$log/bounded.bin" > "$log/bounded_accuracy.log" 2>&1
for args in '' 'src/tsp-cuda/d493.tsp 0 1' 'src/tsp-cuda/d493.tsp 1 0' 'src/tsp-cuda/d493.tsp -1 1' 'src/tsp-cuda/d493.tsp 1 nope' 'src/tsp-cuda/d493.tsp 999999999999 1' '/nonexistent-tsp-input 1 1'; do
  if src/tsp-serial/main $args >> "$log/cli.log" 2>&1; then
    echo "Unexpected CLI acceptance: $args"; exit 3
  fi
done
for input in src/tsp-serial/Makefile src/tsp-serial/main.cpp src/tsp-serial/tests/truncated.tsp src/tsp-serial/tests/nonfinite.tsp src/tsp-serial/tests/badlabel.tsp; do
  if src/tsp-serial/main "$input" 1 1 >> "$log/cli.log" 2>&1; then exit 3; fi
done
echo 'CLI negative cases PASS' >> "$log/cli.log"
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/tsp-serial/accuracy.cpp -o "$log/accuracy_san" > "$log/san_build.log" 2>&1
ASAN_OPTIONS=detect_leaks=1 "$log/accuracy_san" src/tsp-cuda/d493.tsp "$log/bounded.bin" > "$log/san.log" 2>&1
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/tsp-serial/main.cpp -o "$log/main_san" >> "$log/san_build.log" 2>&1
ASAN_OPTIONS=detect_leaks=1 "$log/main_san" src/tsp-cuda/d493.tsp 1 2 > "$log/san_native.log" 2>&1
cmake -S src/tsp-serial -B "$log/cmake-build" -DCMAKE_BUILD_TYPE=Release > "$log/cmake.log" 2>&1
cmake --build "$log/cmake-build" >> "$log/cmake.log" 2>&1
ctest --test-dir "$log/cmake-build" --output-on-failure >> "$log/cmake.log" 2>&1
TSP_CAPTURE="$log/cmake.bin" "$log/cmake-build/main" src/tsp-cuda/d493.tsp 1 1 > "$log/cmake_native.log" 2>&1
"$log/cmake-build/accuracy" src/tsp-cuda/d493.tsp "$log/cmake.bin" > "$log/cmake_accuracy.log" 2>&1
if rg -n 'omp_get_|#pragma omp|omp_serial_stub|__syncthreads|__global__|immintrin|std::thread' src/tsp-serial/*.{cpp,h}; then
  echo 'source audit FAIL'; exit 3
fi
echo 'build/bounded-source/math/SAN/CMake/CLI/source-audit PASS' > "$log/bounded_gates.result"
