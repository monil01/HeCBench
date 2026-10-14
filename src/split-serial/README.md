# Serial split

`make run` preserves the original 33,554,432 keys, 1,000 persistent-state
repetitions, seed512, rand()%16 input and 512-key block boundaries. It recomputes
all four bit partitions in every repetition, even after blocks become sorted.
No cached outputs, omitted repetitions or histogram-only timed paths.

Source warp/CTA scans add exact unsigned predicate counts up to512. Sequential
exclusive prefix counts reproduce source rank4 exactly; stable scatter/gather
removes only the unobservable bank-conflict storage layout. The original
blockwise sorted-order and per-key frequency verifier is retained. Original
valid-input FAIL process status remains zero; invalid CLI now fails.

Plain host C++17 Make/CMake; no OpenMP, threading or authored SIMD. `make check`
uses independent stable-sort with high-bit tags, multiple blocks/persistent
repetitions and native verifier faults. Source phase checks, full standard and
sanitizer evidence live in private porting state; no GPU execution is claimed.
