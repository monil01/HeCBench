# Serial bonds reference

`make run` executes the original million bonds and100 repeats, then two
independent source CPU reference calls. All four million prices/accruals/yields
are checked for finiteness and against the runbook default1e-3 scaled output
tolerance (the source provides no output tolerance). The internal yield solver
threshold1e-8 and all float arithmetic are unchanged.

`make check` independently checks44196 calendar serials and leap-month advance.
The calendar retains source Excel-1900 leap-day semantics. It exposed an
original GPU-side typo:2019 used2017's offset42735; the serial table now uses
43465, agreeing with the CPU/calendar oracle. Standard dates1998..2001 are
unaffected. The original nonserial code is not modified.

Parent-only Make/CMake compilation avoids duplicate/incomplete fragments.
Original independent CPU helpers are included locally (line endings normalized),
with no SYCL/compiler dependency. Actual host timings replace GPU timing labels.
Final original standard, full independent reference, CMake and ASan/UBSan
calendar tests pass. No GPU execution or bitwise GPU match is claimed.
