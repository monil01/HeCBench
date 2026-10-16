# Serial reverse

The original length256 and GNU default engine seeded123 are retained. Each
iteration samples100..9999 and physically performs that many shared-tile
load/reverse/store phases; no parity shortcut or cached production output.
The kernel is an opaque non-LTO translation unit. Source timing and PASS/FAIL
labels, including its valid-input failure exit convention, are unchanged.
P1 safety repair: malformed/nonpositive/overflow iteration arguments now fail.

`REVERSE_CAPTURE=new-path ./main 17` saves every actual sampled count and every
whole output, outside timing. `python3 check.py new-path` independently checks
the modular LCG, source uniform rejection/scaling and reversal-involution math.
The source CPU gold arrays agree with that exact theorem; no tolerance applies.
This explicit RNG ABI is GNU libstdc++ default_random_engine=minstd_rand0;
other C++ library engine/distribution choices are not silently asserted equal.
Make still defaults to100 iterations. Verification may use17 and boundary1/2.
