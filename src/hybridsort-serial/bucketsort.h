#ifndef __BUCKETSORT
#define __BUCKETSORT

#define LOG_DIVISIONS	10
#define DIVISIONS		(1 << LOG_DIVISIONS)

#define BUCKET_WARP_LOG_SIZE	5
#define BUCKET_WARP_N			1

#ifdef BUCKET_WG_SIZE_1
#define BUCKET_THREAD_N BUCKET_WG_SIZE_1
#else
#define BUCKET_THREAD_N			(BUCKET_WARP_N << BUCKET_WARP_LOG_SIZE)
#endif
#define BUCKET_BLOCK_MEMORY		(DIVISIONS * BUCKET_WARP_N)
#define BUCKET_BAND				128

#define HISTOGRAM_BIN_COUNT  1024
#define HISTOGRAM_BLOCK_MEMORY  (3 * HISTOGRAM_BIN_COUNT)
//#define IMUL(a, b) cl::sycl::mul24(a, b)
#define IMUL(a, b) (a*b)

void bucketSort(float *d_input, float *d_output, int listsize,
				int *sizes, int *nullElements, float minimum, float maximum,
				unsigned int *origOffsets);
double getBucketTime();
void histogram1024(unsigned*, const float*, int, float, float);
void calcPivotPoints(float*, int, int, int, float, float, float*, float);
int bucketIndex(float, const float*);
void bucketCount(const float*, int*, unsigned*, const float*, int);
void bucketPrefix(unsigned*, unsigned*, int);
void alignBuckets(const unsigned*, int*, int*, unsigned*, unsigned*);
void bucketScatter(const float*, const int*, float*, const unsigned*, const unsigned*, int);

// define float4 
typedef struct {
	float x;
	float y;
	float z;
	float w;
} float4;

#endif
