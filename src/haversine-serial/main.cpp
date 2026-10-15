#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include <cmath>
#include "distance.h"

void distance_device(const double4* loc, double* dist, const int N, const int iteration);

bool verify(int size, const double *output, const double *expected_output) {
  bool ok=true;
  double error_rate = 0;
  for (int i = 0; i < size; i++) {
    if(!std::isfinite(output[i])||!std::isfinite(expected_output[i])) ok=false;
    if(std::fabs(output[i]-expected_output[i])>1e-3*std::max(1.0,std::fabs(expected_output[i])))ok=false;
    if (fabs(output[i] - expected_output[i]) > error_rate) {
      error_rate = fabs(output[i] - expected_output[i]);
    }
  }
  printf("The maximum error in distance is %f\n", error_rate);
  if(!ok) fprintf(stderr,"Haversine verification FAIL: nonfinite or mismatched distance\n");
  return ok;
}


struct Buffers {
  double4 *input=nullptr;double *output=nullptr,*expected=nullptr;
  ~Buffers(){free(input);free(output);free(expected);}
};
static int positive(const char *s) {
  errno=0;char *end=nullptr;long value=strtol(s,&end,10);
  if(errno||end==s||*end||value<1||value>INT_MAX)throw std::runtime_error("repeat must be a positive integer");
  return int(value);
}
static void write_items(FILE *f,const void *p,size_t size,size_t count) {
  if(fwrite(p,size,count,f)!=count)throw std::runtime_error("snapshot write failed");
}

int main(int argc, char* argv[]) {
 try {
  if (argc != 3) {
    printf("Usage: %s <file> <repeat>\n", argv[0]);
    return 1;
  }
  const char* filename = argv[1];
  const int repeat = positive(argv[2]);

  printf("Reading city locations from file %s...\n", filename);
  FILE* fp = fopen(filename, "r");
  if (fp == NULL) {
    perror ("Error opening the file");
    exit(-1);
  }

  int num_cities = 2097152; // 2 ** 21
  int num_ref_cities = 6; // bombay, melbourne, waltham, moscow, glasgow, morocco
  int index_map[] ={436483, 1952407, 627919, 377884, 442703, 1863423};
  int N = num_cities * num_ref_cities;
  int city = 0;
  double lat, lon;

  Buffers memory;
  double4* input  = (double4*) aligned_alloc(4096, N*sizeof(double4));
  double*  output = (double*) aligned_alloc(4096, N*sizeof(double));
  double*  expected_output = (double*) malloc(N*sizeof(double));

  memory.input=input;memory.output=output;memory.expected=expected_output;
  if(!input||!output||!expected_output){fclose(fp);throw std::runtime_error("allocation failed");}
  while(city<num_cities) {
    int fields=fscanf(fp,"%lf %lf",&lat,&lon);
    if(fields!=2||!std::isfinite(lat)||!std::isfinite(lon)||lat < -90||lat > 90||lon < -180||lon > 180) {
      fclose(fp);throw std::runtime_error("input requires 2097152 finite latitude/longitude pairs in geographic range");
    }
    input[city].x = lat;
    input[city].y = lon;
    city++;
    if (city == num_cities) break;
  }
  fclose(fp);

  // duplicate for "num_ref_cities"
  for (int c = 1;  c < num_ref_cities; c++) {
    std::copy(input, input+num_cities, input+c*num_cities);
  }
  // each reference city is compared with 'num_cities' cities
  for (int c = 0;  c < num_ref_cities; c++) {
    int index = index_map[c] - 1;
    for(int j = c*num_cities; j < (c+1)*num_cities; ++j) {
      input[j].z = input[index].x;
      input[j].w = input[index].y;
    }
  }

  // run on the host for verification
  for (int i = 0; i < N; i++)
  {
    double a_lat = input[i].x;
    double a_lon = input[i].y;
    double b_lat = input[i].z;
    double b_lon = input[i].w;

    auto ax = a_lon * DEGREE_TO_RADIAN;
    auto ay = a_lat * DEGREE_TO_RADIAN;
    auto bx = b_lon * DEGREE_TO_RADIAN;
    auto by = b_lat * DEGREE_TO_RADIAN;

    // haversine formula
    auto x        = (bx - ax) / 2.0;
    auto y        = (by - ay) / 2.0;
    auto sinysqrd = sin(y) * sin(y);
    auto sinxsqrd = sin(x) * sin(x);
    auto scale    = cos(ay) * cos(by);
    expected_output[i] = 2.0 * EARTH_RADIUS_KM * asin(sqrt(sinysqrd + sinxsqrd * scale));
  }

  distance_device(input, output, N, repeat);

  bool ok=verify(N, output, expected_output);
  const char *path=getenv("HAVERSINE_DUMP");
  if(path && *path) {
    FILE *dump=fopen(path,"wb");if(!dump)throw std::runtime_error("cannot open HAVERSINE_DUMP");
    int header[5]={0x48415631,num_cities,num_ref_cities,N,repeat};
    write_items(dump,header,sizeof(int),5);
    write_items(dump,&haversine_calls,sizeof(uint64_t),1);
    write_items(dump,&haversine_evaluations,sizeof(uint64_t),1);
    write_items(dump,input,sizeof(double4),N);
    write_items(dump,output,sizeof(double),N);
    write_items(dump,expected_output,sizeof(double),N);
    if(fclose(dump))throw std::runtime_error("snapshot close failed");
  }

  return ok?0:2;
 }catch(const std::exception &e){fprintf(stderr,"Haversine error: %s\n",e.what());return 1;}
}

