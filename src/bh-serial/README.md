Plain serial ECL-BH reference
===========================

`make run` preserves the CUDA Makefile workload: 100000 bodies, 100 timesteps.
The catalogue's smaller test is `./main 300 30`. Both arguments are required;
zero timesteps are accepted. `make DEBUG=yes` prints the original three
result lines per body. The normal program preserves the original banner,
configuration, and `Total kernel execution time` line; the original has no
PASS/FAIL self-check.

The reference is `../bh-cuda/main.cu` (ECL-BH v4.5). Every timed stage is
present: bounding box/root setup, child clearing, octree insertion, summary
clearing, mass/count summarization, octant sorting/child compaction, force
calculation with velocity correction, and integration. Initialization uses
the original seed-7 generator and Plummer distribution, double intermediate
initialization, float state, timestep 0.025, softening squared 0.0025, and
opening angle 0.5. Setup and verification are outside timing.

The CUDA force walk accepts a cell only if all active bodies in a group of
32 sorted bodies meet the opening test. This port processes those same
groups using ordinary scalar loops; replacing that condition with independent
per-body walks would change the approximation. Parent cells are allocated
above their children, allowing serial bottom-up summaries and top-down
sorting without locks or polling. Child accumulation remains in octant order.

CPU reciprocal square root is `1.f / sqrt(float)` rather than CUDA's approximate
`rsqrtf`. Floating contraction is disabled to make host rounding explicit.
Invalid capacity/depth situations report errors instead of writing outside
the fixed source limits. Acceleration starts at zero, defining the source's
otherwise uninitialized DEBUG acceleration output for zero timesteps; it has
no effect on positive-step simulations, whose initial force overwrites it.

Independent accuracy check:

```
g++ -std=c++17 -O2 -ffp-contract=off accuracy.cpp -o /tmp/bh-accuracy
/tmp/bh-accuracy
/tmp/bh-accuracy 100000 1
```

The check reconstructs an octree by recursively partitioning complete body
sets, rather than calling the production insertion algorithm twice. It uses
double-precision leaf moments and recursive force summation; verifies the
body order, root population/moments, all acceleration components, velocity
correction, and integrated state on each step; and independently reproduces
initialization. For up to 32 bodies it additionally verifies symmetric direct
pair interactions, with no tree involved. No tolerance exists in the source;
every floating comparison uses `1e-3 * max(1, abs(expected))`.

For sanitizers compile the accuracy driver with `-O1 -g
-fsanitize=address,undefined -fno-omit-frame-pointer` and run it. CUDA/OMP
comparison availability and measured validation evidence are recorded in
`.porting-state/porting_logs/bh-serial/` at the repository root. No data files
are needed; the standard workload is the original generated distribution.
