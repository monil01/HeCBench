#!/bin/bash
set -euo pipefail
data=../local-ht-cuda/locassm_data
files=(localassm_extend_7-21.dat localassm_extend_1-33.dat localassm_extend_7-55.dat localassm_extend_9-77.dat)
kmers=(21 33 55 77)
for i in 0 1 2 3; do
    k=${kmers[$i]}
    echo "running test for Kmer size: $k"
    ./main "$data/${files[$i]}" "$k" test-out.dat > "${k}_result.log"
    LC_ALL=C sort test-out.dat > sorted_new
    LC_ALL=C sort "$data/res_${files[$i]}" > sorted_res
    if cmp -s sorted_new sorted_res; then
        echo "Test for Kmer size: $k PASSED!"
    else
        echo "Test for Kmer size: $k FAILED!"
        exit 1
    fi
done
