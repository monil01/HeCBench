#include <cfloat>
#include <cerrno>
#include <climits>
#include <iostream>
#include <sstream>
#include <chrono>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

using namespace std;


#ifdef SINGLE_PRECISION
#define T float
#define EPISON 1e-4
#else
#define T double
#define EPISON 1e-6
#endif

typedef struct {
  T x;
  T y;
} T2;


#ifndef M_SQRT1_2
# define M_SQRT1_2      0.70710678118654752440f
#endif


#define exp_1_8   (T2){  1, -1 }//requires post-multiply by 1/sqrt(2)
#define exp_1_4   (T2){  0, -1 }
#define exp_3_8   (T2){ -1, -1 }//requires post-multiply by 1/sqrt(2)

#define iexp_1_8   (T2){  1, 1 }//requires post-multiply by 1/sqrt(2)
#define iexp_1_4   (T2){  0, 1 }
#define iexp_3_8   (T2){ -1, 1 }//requires post-multiply by 1/sqrt(2)

#ifdef SINGLE_PRECISION
inline T2 exp_i( T phi ) {
  return (T2){ cosf(phi), sinf(phi) };
}
#else
inline T2 exp_i( T phi ) {
  return (T2){ cos(phi), sin(phi) };
}
#endif


// Exact root index symmetry bounds the same-type trigonometric argument.
inline T2 root_of_unity(int index, int period)
{
  int k = index % period;
  if (k < 0) k += period;
  const int quarter = period / 4;
  const int quadrant = (k + period / 8) / quarter;
  const int residual = k - quadrant * quarter;
  T2 value;
  if (residual == 0) {
    value = (T2){1, 0};
  } else if (residual == period / 8 || residual == -period / 8) {
    value = (T2){(T)M_SQRT1_2, residual < 0 ? -(T)M_SQRT1_2 : (T)M_SQRT1_2};
  } else {
    const T angle = (T)M_PI * (T)residual / (T)(period / 2);
    value = exp_i(angle);
  }
  switch (quadrant & 3) {
    case 0: return value;
    case 1: return (T2){-value.y, value.x};
    case 2: return (T2){-value.x, -value.y};
    default: return (T2){value.y, -value.x};
  }
}

inline T2 cmplx_mul( T2 a, T2 b ) { return (T2){ a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x }; }
inline T2 cm_fl_mul( T2 a, T  b ) { return (T2){ b*a.x, b*a.y }; }
inline T2 cmplx_add( T2 a, T2 b ) { return (T2){ a.x + b.x, a.y + b.y }; }
inline T2 cmplx_sub( T2 a, T2 b ) { return (T2){ a.x - b.x, a.y - b.y }; }



#define FFT2(a0, a1)                            \
{                                               \
  T2 c0 = *a0;                           \
  *a0 = cmplx_add(c0,*a1);                    \
  *a1 = cmplx_sub(c0,*a1);                    \
}

#define FFT4(a0, a1, a2, a3)                    \
{                                               \
  FFT2( a0, a2 );                             \
  FFT2( a1, a3 );                             \
  *a3 = cmplx_mul(*a3,exp_1_4);               \
  FFT2( a0, a1 );                             \
  FFT2( a2, a3 );                             \
}

#define FFT8(a)                                                 \
{                                                               \
  FFT2( &a[0], &a[4] );                                       \
  FFT2( &a[1], &a[5] );                                       \
  FFT2( &a[2], &a[6] );                                       \
  FFT2( &a[3], &a[7] );                                       \
  \
  a[5] = cm_fl_mul( cmplx_mul(a[5],exp_1_8) , M_SQRT1_2 );    \
  a[6] =  cmplx_mul( a[6] , exp_1_4);                         \
  a[7] = cm_fl_mul( cmplx_mul(a[7],exp_3_8) , M_SQRT1_2 );    \
  \
  FFT4( &a[0], &a[1], &a[2], &a[3] );                         \
  FFT4( &a[4], &a[5], &a[6], &a[7] );                         \
}

#define IFFT2 FFT2

#define IFFT4( a0, a1, a2, a3 )                 \
{                                               \
  IFFT2( a0, a2 );                            \
  IFFT2( a1, a3 );                            \
  *a3 = cmplx_mul(*a3 , iexp_1_4);            \
  IFFT2( a0, a1 );                            \
  IFFT2( a2, a3);                             \
}

#define IFFT8( a )                                              \
{                                                               \
  IFFT2( &a[0], &a[4] );                                      \
  IFFT2( &a[1], &a[5] );                                      \
  IFFT2( &a[2], &a[6] );                                      \
  IFFT2( &a[3], &a[7] );                                      \
  \
  a[5] = cm_fl_mul( cmplx_mul(a[5],iexp_1_8) , M_SQRT1_2 );   \
  a[6] = cmplx_mul( a[6] , iexp_1_4);                         \
  a[7] = cm_fl_mul( cmplx_mul(a[7],iexp_3_8) , M_SQRT1_2 );   \
  \
  IFFT4( &a[0], &a[1], &a[2], &a[3] );                        \
  IFFT4( &a[4], &a[5], &a[6], &a[7] );                        \
}


#include "reference.h"

// One original logical team per 512-point transform, all 64 lanes.
// Separate complete lane loops preserve each shared-memory publication/barrier.
void fft1D_512 (T2* source, const int n_ffts) {
  const int reversed[] = {0,4,2,6,1,5,3,7};
  const int SIZE = 64;
  for (int team = 0; team < n_ffts; team++) {
    T smem[8*8*9];
    T2 buffer[8*SIZE];

    for (int tid = 0; tid < SIZE; tid++) {
      int blockIdx = team * 512 + tid;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i] = source[blockIdx+i*64];
      FFT8( data );
      #ifdef UNROLL
        data[1] = cmplx_mul( data[1],root_of_unity(-reversed[1]*tid,512) );
        data[2] = cmplx_mul( data[2],root_of_unity(-reversed[2]*tid,512) );
        data[3] = cmplx_mul( data[3],root_of_unity(-reversed[3]*tid,512) );
        data[4] = cmplx_mul( data[4],root_of_unity(-reversed[4]*tid,512) );
        data[5] = cmplx_mul( data[5],root_of_unity(-reversed[5]*tid,512) );
        data[6] = cmplx_mul( data[6],root_of_unity(-reversed[6]*tid,512) );
        data[7] = cmplx_mul( data[7],root_of_unity(-reversed[7]*tid,512) );
      #else
        for( int j = 1; j < 8; j++ ){
            data[j] = cmplx_mul( data[j],root_of_unity(-reversed[j]*tid,512) );
        }
      #endif
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*66] = data[reversed[i]].x;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].x = smem[lo*66+hi+i*8];
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*66] = data[reversed[i]].y;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].y = smem[lo*66+hi+i*8];
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3;
      T2 *data = buffer + tid * 8;
      FFT8( data );
      #ifdef UNROLL
        data[1] = cmplx_mul( data[1],root_of_unity(-reversed[1]*hi,64) );
        data[2] = cmplx_mul( data[2],root_of_unity(-reversed[2]*hi,64) );
        data[3] = cmplx_mul( data[3],root_of_unity(-reversed[3]*hi,64) );
        data[4] = cmplx_mul( data[4],root_of_unity(-reversed[4]*hi,64) );
        data[5] = cmplx_mul( data[5],root_of_unity(-reversed[5]*hi,64) );
        data[6] = cmplx_mul( data[6],root_of_unity(-reversed[6]*hi,64) );
        data[7] = cmplx_mul( data[7],root_of_unity(-reversed[7]*hi,64) );
      #else
        for( int j = 1; j < 8; j++ ){
            data[j] = cmplx_mul( data[j],root_of_unity(-reversed[j]*hi,64) );
        }
      #endif
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*72] = data[reversed[i]].x;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].x = smem[hi*72+lo+i*8];
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*72] = data[reversed[i]].y;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].y = smem[hi*72+lo+i*8];
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int blockIdx = team * 512 + tid;
      T2 *data = buffer + tid * 8;
      FFT8( data );
      for (int i = 0; i < 8; i++)
        source[blockIdx+i*64] = data[reversed[i]];
    }
  }
}

void ifft1D_512 (T2* source, const int n_ffts) {
  const int reversed[] = {0,4,2,6,1,5,3,7};
  const int SIZE = 64;
  for (int team = 0; team < n_ffts; team++) {
    T smem[8*8*9];
    T2 buffer[8*SIZE];

    for (int tid = 0; tid < SIZE; tid++) {
      int blockIdx = team * 512 + tid;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i] = source[blockIdx+i*64];
      IFFT8( data );
      #ifdef UNROLL
        data[1] = cmplx_mul( data[1],root_of_unity(reversed[1]*tid,512) );
        data[2] = cmplx_mul( data[2],root_of_unity(reversed[2]*tid,512) );
        data[3] = cmplx_mul( data[3],root_of_unity(reversed[3]*tid,512) );
        data[4] = cmplx_mul( data[4],root_of_unity(reversed[4]*tid,512) );
        data[5] = cmplx_mul( data[5],root_of_unity(reversed[5]*tid,512) );
        data[6] = cmplx_mul( data[6],root_of_unity(reversed[6]*tid,512) );
        data[7] = cmplx_mul( data[7],root_of_unity(reversed[7]*tid,512) );
      #else
        for( int j = 1; j < 8; j++ )
            data[j] = cmplx_mul(data[j] , root_of_unity(reversed[j]*tid,512) );
      #endif
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*66] = data[reversed[i]].x;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].x = smem[lo*66+hi+i*8];
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*66] = data[reversed[i]].y;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].y = smem[lo*66+hi+i*8];
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3;
      T2 *data = buffer + tid * 8;
      IFFT8( data );
      #ifdef UNROLL
        data[1] = cmplx_mul( data[1],root_of_unity(reversed[1]*hi,64) );
        data[2] = cmplx_mul( data[2],root_of_unity(reversed[2]*hi,64) );
        data[3] = cmplx_mul( data[3],root_of_unity(reversed[3]*hi,64) );
        data[4] = cmplx_mul( data[4],root_of_unity(reversed[4]*hi,64) );
        data[5] = cmplx_mul( data[5],root_of_unity(reversed[5]*hi,64) );
        data[6] = cmplx_mul( data[6],root_of_unity(reversed[6]*hi,64) );
        data[7] = cmplx_mul( data[7],root_of_unity(reversed[7]*hi,64) );
      #else
        for( int j = 1; j < 8; j++ )
            data[j] = cmplx_mul(data[j] , root_of_unity(reversed[j]*hi,64) );
      #endif
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*72] = data[reversed[i]].x;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].x = smem[hi*72+lo+i*8];
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) smem[hi*8+lo+i*72] = data[reversed[i]].y;
    }
    for (int tid = 0; tid < SIZE; tid++) {
      int hi = tid>>3, lo = tid&7;
      T2 *data = buffer + tid * 8;
      for (int i = 0; i < 8; i++) data[i].y = smem[hi*72+lo+i*8];
    }

    for (int tid = 0; tid < SIZE; tid++) {
      int blockIdx = team * 512 + tid;
      T2 *data = buffer + tid * 8;
      IFFT8( data );
      for (int i = 0; i < 8; i++) {
        data[i].x = data[i].x / (T)512;
        data[i].y = data[i].y / (T)512;
      }
      for (int i = 0; i < 8; i++)
        source[blockIdx+i*64] = data[reversed[i]];
    }
  }
}

// Optional complete evidence, exclusive creation and outside timed transforms.
static void capture(const char* name, const T2* values, unsigned long bytes)
{
  const char* directory = getenv("FFT_CAPTURE_DIR");
  if (!directory) return;
  char path[4096];
  int n = snprintf(path,sizeof(path),"%s/%s",directory,name);
  if (n < 0 || static_cast<size_t>(n) >= sizeof(path)) {
    fprintf(stderr,"Capture path too long\n"); exit(2);
  }
  FILE* file = fopen(path,"wbx");
  if (!file) { perror(path); exit(2); }
  bool good = fwrite(values,1,bytes,file) == bytes;
  int closed = fclose(file);
  if (!good || closed) { fprintf(stderr,"Capture write failed: %s\n",path); exit(2); }
}

static bool integer(const char* text, int minimum, int maximum, int& result)
{
  if (!*text) return false;
  for (const char* p = text; *p; ++p) if (*p < '0' || *p > '9') return false;
  errno = 0;
  char* end;
  long value = strtol(text,&end,10);
  if (errno || *end || value < minimum || value > maximum) return false;
  result = static_cast<int>(value);
  return true;
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    printf("Usage: %s <problem size> <number of passes>\n", argv[0]);
    printf("Problem size [0-3]: 0=1M, 1=8M, 2=96M, 3=256M\n");
    return 1;
  }

  srand(2);
  int i;

  int select, passes;
  if (!integer(argv[1],0,3,select) || !integer(argv[2],1,INT_MAX,passes)) {
    fprintf(stderr,"problem size must be 0-3 and passes a positive integer\n");
    return 1;
  }
  bool any_error = false;

  // Convert to MB
  int probSizes[4] = { 1, 8, 96, 256 };
  unsigned long bytes = probSizes[select];
  bytes *= 1024 * 1024;

  // now determine how much available memory will be used
  int half_n_ffts = bytes / (512*sizeof(T2)*2);
  const int n_ffts = half_n_ffts * 2;
  const int half_n_cmplx = half_n_ffts * 512;
  unsigned long used_bytes = half_n_cmplx * 2 * sizeof(T2);
  const int N = half_n_cmplx*2;

  fprintf(stdout, "used_bytes=%lu, N=%d\n", used_bytes, N);

  // allocate host memory, in-place FFT/iFFT operations
  T2 *source = (T2*) malloc (used_bytes);

  // Verification
  T2 *reference = (T2*) malloc (used_bytes);

  // init host memory...
  for (i = 0; i < half_n_cmplx; i++) {
    source[i].x = sinf(i / powf(10000, i % 768 / 384));
    source[i].y = cosf(i / powf(10000, i % 768 / 384));
    source[i+half_n_cmplx].x = source[i].x;
    source[i+half_n_cmplx].y= source[i].y;
  }

  memcpy(reference, source, used_bytes);
  capture("input.bin",source,used_bytes);

  {
    fft1D_512(source, n_ffts);

    // verify FFT
    fft1D_512_reference<64>(reference, n_ffts);

    bool error = false;
    for (int i = 0; i < N; i++) {
      if (fabs((T)source[i].x - (T)reference[i].x) > EPISON) {
        //std::cout << i << " " << (T)source[i].x << " " << (T)reference[i].x << std::endl;
        error = true;
        break;
      }
      if (fabs((T)source[i].y - (T)reference[i].y) > EPISON) {
        //std::cout << i << " " << (T)source[i].y << " " << (T)reference[i].y << std::endl;
        error = true;
        break;
      }
    }
    std::cout << "FFT " << (error ? "FAIL" : "PASS")  << std::endl;
    any_error = any_error || error;
    capture("forward.bin",source,used_bytes);

    ifft1D_512(source, n_ffts);

    // verify iFFT
    error = false;
    for (int i = 0; i < N; i++) {
      int j = i % half_n_cmplx;
      if (fabs((T)source[i].x - (T)sinf(j / powf(10000, j%768/384))) > EPISON) {
        error = true;
        break;
      }
      if (fabs((T)source[i].y - (T)cosf(j / powf(10000, j%768/384))) > EPISON) {
        error = true;
        break;
      }
    }
    std::cout << "iFFT " << (error ? "FAIL" : "PASS")  << std::endl;
    any_error = any_error || error;
    capture("inverse.bin",source,used_bytes);

    auto start = std::chrono::steady_clock::now();

    for (int k=0; k<passes; k++) {
      fft1D_512(source, n_ffts);
      ifft1D_512(source, n_ffts);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::cout << "Average kernel execution time " << (time * 1e-9f) / passes << " (s)\n";
    capture("final.bin",source,used_bytes);
  }

  free(reference);
  free(source);

  return any_error ? 1 : 0;
}
