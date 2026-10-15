/* 
 * NMS Benchmarking Framework
 *
 * "Work-Efficient Parallel Non-Maximum Suppression Kernels"
 * Copyright (c) 2019 David Oro et al.
 * 
 * This program is free software: you can redistribute it and/or modify  
 * it under the terms of the GNU General Public License as published by  
 * the Free Software Foundation, version 3.
 *
 * This program is distributed in the hope that it will be useful, but 
 * WITHOUT ANY WARRANTY; without even the implied warranty of 
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU 
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License 
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <chrono>
#include <errno.h>
#include <limits.h>
#include <ctype.h>

typedef struct { float x; float y; float z; float w; } float4 ;

#define MAX_DETECTIONS  4096
#define N_PARTITIONS    32

void print_help()
{
  printf("\nUsage: nmstest  <detections.txt>  <output.txt>\n\n");
  printf("               detections.txt -> Input file containing the coordinates, width, and scores of detected objects\n");
  printf("               output.txt     -> Output file after performing NMS\n");
  printf("               repeat         -> Kernel execution count\n\n");
}

/* Gets the optimal X or Y dimension for a given thread block */
int get_optimal_dim(int val)
{
  int div, neg, cntneg, cntpos;

  /* We start figuring out if 'val' is divisible by 16 
     (e.g. optimal 16x16 thread block of maximum GPU occupancy */

  neg = 1;
  div = 16;
  cntneg = div;
  cntpos = div;

  /* In order to guarantee the ending of this loop if 'val' is 
     a prime number, we limit the loop to 5 iterations */

  for(int i=0; i<5; i++)
  {
    if(val % div == 0)
      return div;

    if(neg)
    {
      cntneg--;
      div = cntneg;
      neg = 0;
    }
    else
    {
      cntpos++;
      div = cntpos;
      neg = 1;
    }
  }

  return 16;
}


/* Gets an upper limit for 'val' multiple of the 'mul' integer */
int get_upper_limit(int val, int mul)
{
  int cnt = mul;

  /* The upper limit must be lower than
     the maximum allowed number of detections */

  while(cnt < val)
    cnt += mul;

  if(cnt > MAX_DETECTIONS)
    cnt = MAX_DETECTIONS;

  return cnt;
}

// Literal source all-pairs map: asymmetric coverage, NOT IoU/greedy NMS.
void generate_nms_bitmap(const float4 *points, unsigned char *nmsbitmap, int limit)
{
  for (int i = 0; i < limit; i++) {
    for (int j = 0; j < limit; j++) {
      if(points[i].w < points[j].w)
      {
        float area = (points[j].z + 1.0f) * (points[j].z + 1.0f);
        float w = fmaxf(0.0f, fminf(points[i].x + points[i].z, points[j].x + points[j].z) -
            fmaxf(points[i].x, points[j].x) + 1.0f);
        float h = fmaxf(0.0f, fminf(points[i].y + points[i].z, points[j].y + points[j].z) -
            fmaxf(points[i].y, points[j].y) + 1.0f);
        nmsbitmap[i * MAX_DETECTIONS + j] = (((w * h) / area) < 0.3f) && (points[j].z != 0);
      }
    }
  }
}

void reduce_nms_bitmap(const unsigned char *nmsbitmap, unsigned char *pointsbitmap, int ndetections)
{
  const int lanes = MAX_DETECTIONS / N_PARTITIONS;
  for (int bid = 0; bid < ndetections; ++bid) {
#ifdef BYTE_ATOMIC
    unsigned char s = 1;
#else
    unsigned s = 1;
#endif
    // Lane0 initialization is published before any lane reads it. Each outer
    // iteration is one original barrier-separated 128-lane partition.
    for (int partition = 0; partition < N_PARTITIONS; ++partition) {
      for (int lid = 0; lid < lanes; ++lid) {
        int idx = bid * MAX_DETECTIONS + partition * lanes + lid;
        s &= nmsbitmap[idx];
      }
    }
    // Original final barrier precedes every lane's identical publication.
    for (int lid = 0; lid < lanes; ++lid) pointsbitmap[bid] = s;
  }
}

// 1=record,0=EOF,-1=invalid. Keep decimal integer->FP32 and strtof rounding,
// but define malformed/oversized input instead of overrunning source buffers.
int read_detection(FILE *fp, int &x, int &y, int &w, float &score)
{
  char line[4096];
  while (fgets(line, sizeof line, fp)) {
    if (!strchr(line, '\n') && !feof(fp)) return -1;
    char *p = line;
    while (isspace((unsigned char)*p)) ++p;
    if (!*p) continue;
    int values[3];
    for (int i = 0; i < 3; ++i) {
      char *end;
      errno = 0;
      long value = strtol(p, &end, 10);
      if (errno || end == p || value < INT_MIN || value > INT_MAX || *end != ',') return -1;
      if (double(float(value)) < INT_MIN || double(float(value)) > INT_MAX) return -1;
      values[i] = (int)value;
      p = end + 1;
    }
    char *end;
    score = strtof(p, &end);
    if (end == p || !isfinite(score)) return -1;
    while (isspace((unsigned char)*end)) ++end;
    if (*end) return -1;
    x = values[0]; y = values[1]; w = values[2];
    return 1;
  }
  return ferror(fp) ? -1 : 0;
}

int main(int argc, char *argv[])
{
  int x, y, w;
  float score;

  if(argc != 4)
  {
    print_help();
    return 1;
  }
  char *repeat_end;
  errno = 0;
  long parsed_repeat = strtol(argv[3], &repeat_end, 10);
  if (errno || repeat_end == argv[3] || *repeat_end || parsed_repeat <= 0 || parsed_repeat > INT_MAX) {
    fprintf(stderr, "Error: repeat must be a positive int.\n");
    return 1;
  }
  const int repeat = (int)parsed_repeat;

  /* Read input detection coordinates from the text file */
  int ndetections = 0;

  FILE *fp = fopen(argv[1], "r");
  if (!fp)
  {
    printf("Error: Unable to open file %s for input detection coordinates.\n", argv[1]);
    return -1;
  }

  /* Memory allocation in the host memory address space */
  float4* points = (float4*) malloc(sizeof(float4) * MAX_DETECTIONS);
  if(!points)
  {
    printf("Error: Unable to allocate CPU memory.\n");
    fclose(fp);
    return -1;
  }

  memset(points, 0, sizeof(float4) * MAX_DETECTIONS);

  int record_status;
  while ((record_status = read_detection(fp, x, y, w, score)) == 1)
  {
    if (ndetections == MAX_DETECTIONS)
    {
      fprintf(stderr, "Error: maximum4096 detections exceeded.\n");
      fclose(fp); free(points);
      return -1;
    }

    points[ndetections].x = (float) x;       // x coordinate
    points[ndetections].y = (float) y;       // y coordinate
    points[ndetections].z = (float) w;       // window dimensions
    points[ndetections].w = score;           // score

    ndetections++;
  }
  if (record_status < 0 || ndetections == 0) {
    printf("Error: Invalid file format in line %d when reading %s\n", ndetections, argv[1]);
    fclose(fp); free(points);
    return -1;
  }

  printf("Number of detections read from input file (%s): %d\n", argv[1], ndetections);

  fclose(fp);

  /* CPU array for storing the detection bitmap */
  unsigned char* pointsbitmap = (unsigned char*) malloc(sizeof(unsigned char) * MAX_DETECTIONS);
  if (!pointsbitmap) { free(points); fprintf(stderr, "Error: allocation failed.\n"); return -1; }
  memset(pointsbitmap, 0, sizeof(unsigned char) * MAX_DETECTIONS);

  unsigned char* nmsbitmap = (unsigned char*) malloc(sizeof(unsigned char) * MAX_DETECTIONS * MAX_DETECTIONS);
  if (!nmsbitmap) { free(points); free(pointsbitmap); fprintf(stderr, "Error: allocation failed.\n"); return -1; }
  memset(nmsbitmap, 1, sizeof(unsigned char) * MAX_DETECTIONS * MAX_DETECTIONS);

  /* We build up the non-maximum supression bitmap matrix by removing overlapping windows */
  const int limit = get_upper_limit(ndetections, 16);

  {
    auto start = std::chrono::steady_clock::now();

    for (int n = 0; n < repeat; n++) {
      generate_nms_bitmap(points, nmsbitmap, limit);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time (generate_nms_bitmap): %f (s)\n", (time * 1e-9f) / repeat);

    start = std::chrono::steady_clock::now();

    /* Then we perform a reduction for generating a point bitmap vector */
    for (int n = 0; n < repeat; n++) {
      reduce_nms_bitmap(nmsbitmap, pointsbitmap, ndetections);
    }

    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time (reduce_nms_bitmap): %f (s)\n", (time * 1e-9f) / repeat);
  }

  fp = fopen(argv[2], "w");
  if (!fp)
  {
    printf("Error: Unable to open file %s for detection outcome.\n", argv[2]);
    free(points); free(pointsbitmap); free(nmsbitmap);
    return -1;
  }

  int totaldets = 0;
  for(int i = 0; i < ndetections; i++)
  {
    if(pointsbitmap[i])
    {
      x = (int) points[i].x;          // x coordinate
      y = (int) points[i].y;          // y coordinate
      w = (int) points[i].z;          // window dimensions
      score = points[i].w;            // score
      if (fprintf(fp, "%d,%d,%d,%f\n", x, y, w, score) < 0) {
        fclose(fp); free(points); free(pointsbitmap); free(nmsbitmap);
        fprintf(stderr, "Error: output write failed.\n"); return -1;
      }
      totaldets++; 
    }
  }
  if (fclose(fp)) {
    free(points); free(pointsbitmap); free(nmsbitmap);
    fprintf(stderr, "Error: output close failed.\n"); return -1;
  }
  printf("Detections after NMS: %d\n", totaldets);

  free(points);
  free(pointsbitmap);
  free(nmsbitmap);

  return 0;
}
