#ifndef DISPATCH_SERIAL_STATS_H
#define DISPATCH_SERIAL_STATS_H
#include <array>
#define WARMUP_RUN_COUNT 100
#define TIMING_RUN_COUNT 1000
#define TOTAL_RUN_COUNT (WARMUP_RUN_COUNT+TIMING_RUN_COUNT)
#define BATCH_SIZE 1000
struct TimingStats { float mean_us,stddev_us; };
TimingStats timing_stats(const std::array<float,TOTAL_RUN_COUNT>&,int batch);
#endif
