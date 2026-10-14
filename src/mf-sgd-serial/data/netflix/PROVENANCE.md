# Original Netflix training data

Recovered 2026-10-13 from the official DaCapo GraphChi data archive:

https://download.dacapobench.org/chopin/data/graphchi-data.zip

The download redirects to the DaCapo project's storage at
https://download-r2.dacapobench.org/chopin/data/graphchi-data.zip.
Only the full `netflix_mm` member is used. The archive also contains trimmed
workloads and GraphChi shards; those are not inputs to this benchmark.

Primary provenance:

- cuMF SGD identifies its source as CMU GraphLab's `netflix_mm` and uses
  `data/netflix/transform.cpp` to skip three header lines and emit native
  int32 user, int32 item, float32 rating, preserving IDs and record order:
  https://github.com/cuMF/cumf_sgd/blob/master/README.md
  https://github.com/cuMF/cumf_sgd/blob/master/data/netflix/transform.cpp
- DaCapo's GraphChi build declares the Washington course mirror of
  `netflix_mm.gz` and identifies it as the full 99,072,112-rating training set:
  https://github.com/dacapobench/dacapobench/blob/master/benchmarks/bms/graphchi/build.xml
- cuMF ALS independently records the original `netflix_mm` size as
  1,471,960,985 bytes and its dimensions as 480,189 users, 17,770 items,
  and 99,072,112 training ratings:
  https://github.com/cuMF/cumf_als/blob/master/data/netflix/prepare_netflix_data.py

The recovered full source has exactly that size and this header:

```text
%%MatrixMarket matrix coordinate real general
% Generated 25-Sep-2011
480189 17770 99072112
```

SHA-256 values:

```text
85be64d2901581dc0435b44178707a0666c47d867fba7470e06dcbd89ffcce4a  graphchi-data.zip
aeb7dc31f868a4167c97ba24a10425e415fae0ba01134ce9f1ef6c0e695b9582  netflix_mm
b57681905eb6b0cd03e10b7579a4bfb7820ccb9e6ce35173eaedd93423df2c74  netflix_train.bin
```

The output is 1,188,865,344 bytes: 99,072,112 twelve-byte records, on this
little-endian int32/IEEE float32 host. Users span 1..480189, items 1..17770,
and all ratings are integers in 1..5. Rating sum is 356,986,963 and mean is
3.603304257811724. No ID subtraction, shuffling, resplitting, or sampling is
performed during conversion.

Every binary triple was also compared with the independently published
cuMF ALS `netflix.tar`, linked from its README:
https://github.com/cuMF/cumf_als/blob/master/README.md
https://drive.google.com/uc?export=download&id=1dR8QVRwiERth1_jeFUwakDXbEzJsqixy
That archive's SHA-256 is
`f4d21e1c39d0d068fa14c9bf956b465a1bd197fc596ff29f19ef42ddc0f07ac8`.
All 99,072,112 users match `R_train_csr.indices.bin + 1`, items match
`R_train_coo.row.bin + 1`, and ratings match `R_train_csr.data.bin` exactly.
This is independent evidence that the original training ratings were
preserved. The ALS arrays were used for validation only, not reconstruction.

To reproduce recovery from the serial benchmark directory:

```sh
bash data/netflix/fetch.sh
make run
```

An already downloaded official archive can be passed to `fetch.sh` as its
single argument. All three checksums are enforced. An existing training
binary is checked and never overwritten. The helper requires bash, curl,
unzip, sha256sum, and g++ (or `CXX`). The converter retains upstream behavior;
the surrounding checksum checks reject incomplete or altered output.

Detailed recovery evidence and the standard-run log are under
`.porting-state/porting_logs/mf-sgd-serial/coordinator-recovery/` at the
repository root. Dataset recovery and input validation do not themselves
establish a passing standard training run; consult `standard-run.log` and
the recovery checkpoint for that result.
