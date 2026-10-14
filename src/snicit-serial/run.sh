#!/bin/bash
# Original full benchmark selection/count/batch/threshold defaults.
set -euo pipefail
for benchmark in A B C D; do
    echo "Running SNICIT on benchmark ${benchmark}..."
    ./main -k "${benchmark}" "$@"
done
