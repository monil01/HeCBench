#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <climits>
#include <cerrno>

typedef struct alignas(16)
{
  float x;
  float y;
  float z;
  float w;
} float4;

const float GDC_DEG_TO_RAD = 3.141592654 / 180.0 ;  /* Degrees to radians */
const float GDC_FLATTENING = 1.0 - ( 6356752.31424518 / 6378137.0 ) ;
const float GDC_ECCENTRICITY = ( 6356752.31424518 / 6378137.0 ) ;
const float GDC_ELLIPSOIDAL = 1.0 / ( 6356752.31414 / 6378137.0 ) / ( 6356752.31414 / 6378137.0 ) - 1.0 ;
const float GC_SEMI_MINOR = 6356752.31424518f;
const float EPS = 0.5e-5f;

float  distance_host ( int /*i*/, float latitude_1, float longitude_1,
                       float latitude_2, float longitude_2 )
{
  if (latitude_1 == latitude_2 && longitude_1 == longitude_2) return 0.0f;
  float  dist ;
  float  rad_latitude_1 ;
  float  rad_latitude_2 ;
  float  rad_longitude_1 ;
  float  rad_longitude_2 ;

  float  BAZ , C , C2A , CU1 , CU2 , CX , CY , CZ ,
         D , E , FAZ , SA , SU1 , SX  , SY , TU1 , TU2 , X , Y ; 

  rad_longitude_1 = longitude_1 * GDC_DEG_TO_RAD ;
  rad_latitude_1 = latitude_1 * GDC_DEG_TO_RAD ;
  rad_longitude_2 = longitude_2 * GDC_DEG_TO_RAD ;
  rad_latitude_2 = latitude_2 * GDC_DEG_TO_RAD ;

  TU1 = GDC_ECCENTRICITY * sinf ( rad_latitude_1 ) /
    cosf ( rad_latitude_1 ) ;
  TU2 = GDC_ECCENTRICITY * sinf ( rad_latitude_2 ) /
    cosf ( rad_latitude_2 ) ;

  CU1 = 1.0f / sqrtf ( TU1 * TU1 + 1.0f ) ;
  SU1 = CU1 * TU1 ;
  CU2 = 1.0f / sqrtf ( TU2 * TU2 + 1.0f ) ;
  dist = CU1 * CU2 ;
  BAZ = dist * TU2 ;
  FAZ = BAZ * TU1 ;
  X = rad_longitude_2 - rad_longitude_1 ;

  do {
    SX = sinf ( X ) ;
    CX = cosf ( X ) ;
    TU1 = CU2 * SX ;
    TU2 = BAZ - SU1 * CU2 * CX ;
    SY = sqrtf ( TU1 * TU1 + TU2 * TU2 ) ;
    CY = dist * CX + FAZ ;
    Y = atan2f ( SY, CY ) ;
    SA = dist * SX / SY ;
    C2A = - SA * SA + 1.0f;
    CZ = FAZ + FAZ ;
    if ( C2A > 0.0f ) CZ = -CZ / C2A + CY ;
    E = CZ * CZ * 2.0f - 1.0f ;
    C = ( ( -3.0f * C2A + 4.0f ) * GDC_FLATTENING + 4.0f ) * C2A *
      GDC_FLATTENING / 16.0f ;
    D = X ;
    X = ( ( E * CY * C + CZ ) * SY * C + Y ) * SA ;
    X = ( 1.0f - C ) * X * GDC_FLATTENING + rad_longitude_2 - rad_longitude_1 ;
  } while ( fabsf ( D - X ) > EPS );

  X = sqrtf ( GDC_ELLIPSOIDAL * C2A + 1.0f ) + 1.0f ;
  X = ( X - 2.0f ) / X ;
  C = 1.0f - X ;
  C = ( X * X / 4.0f + 1.0f ) / C ;
  D = ( 0.375f * X * X - 1.0f ) * X ;
  X = E * CY ;
  dist = 1.0f - E - E ;
  dist = ( ( ( ( SY * SY * 4.0f - 3.0f ) * dist * CZ * D / 6.0f -
          X ) * D / 4.0f + CZ ) * SY * D + Y ) * C * GC_SEMI_MINOR ;
  return dist;
}

void distance_serial(const float4* VA, float* VC, const size_t N, const int iteration) {

  {
    auto start = std::chrono::steady_clock::now();

    for (int n = 0; n < iteration; n++) {

      for (size_t i = 0; i < N; i++) {

        float  dist, BAZ , C , C2A , CU1 , CU2 , CX , CY , CZ ,
               D , E , FAZ , SA , SU1 , SX  , SY , TU1 , TU2 , X , Y ; 

        if (VA[i].x == VA[i].z && VA[i].y == VA[i].w) { VC[i] = 0.0f; continue; }

        const float rad_latitude_1  = VA[i].x * GDC_DEG_TO_RAD ;
        const float rad_longitude_1 = VA[i].y * GDC_DEG_TO_RAD ;
        const float rad_latitude_2  = VA[i].z * GDC_DEG_TO_RAD ;
        const float rad_longitude_2 = VA[i].w * GDC_DEG_TO_RAD ;

        TU1 = GDC_ECCENTRICITY * sinf ( rad_latitude_1 ) /
          cosf ( rad_latitude_1 ) ;
        TU2 = GDC_ECCENTRICITY * sinf ( rad_latitude_2 ) /
          cosf ( rad_latitude_2 ) ;

        CU1 = 1.0f / sqrtf ( TU1 * TU1 + 1.0f ) ;
        SU1 = CU1 * TU1 ;
        CU2 = 1.0f / sqrtf ( TU2 * TU2 + 1.0f ) ;
        dist = CU1 * CU2 ;
        BAZ = dist * TU2 ;
        FAZ = BAZ * TU1 ;
        X = rad_longitude_2 - rad_longitude_1 ;

        do {
          SX = sinf ( X ) ;
          CX = cosf ( X ) ;
          TU1 = CU2 * SX ;
          TU2 = BAZ - SU1 * CU2 * CX ;
          SY = sqrtf ( TU1 * TU1 + TU2 * TU2 ) ;
          CY = dist * CX + FAZ ;
          Y = atan2f ( SY, CY ) ;
          SA = dist * SX / SY ;
          C2A = - SA * SA + 1.0f;
          CZ = FAZ + FAZ ;
          if ( C2A > 0.0f ) CZ = -CZ / C2A + CY ;
          E = CZ * CZ * 2.0f - 1.0f ;
          C = ( ( -3.0f * C2A + 4.0f ) * GDC_FLATTENING + 4.0f ) * C2A *
            GDC_FLATTENING / 16.0f ;
          D = X ;
          X = ( ( E * CY * C + CZ ) * SY * C + Y ) * SA ;
          X = ( 1.0f - C ) * X * GDC_FLATTENING + rad_longitude_2 - rad_longitude_1 ;
        } while ( fabsf ( D - X ) > EPS ) ;

        X = sqrtf ( GDC_ELLIPSOIDAL * C2A + 1.0f ) + 1.0f ;
        X = ( X - 2.0f ) / X ;
        C = 1.0f - X ;
        C = ( X * X / 4.0f + 1.0f ) / C ;
        D = ( 0.375f * X * X - 1.0f ) * X ;
        X = E * CY ;
        dist = 1.0f - E - E ;
        dist = ( ( ( ( SY * SY * 4.0f - 3.0f ) * dist * CZ * D / 6.0f -
                X ) * D / 4.0f + CZ ) * SY * D + Y ) * C * GC_SEMI_MINOR ;
        VC[i] = dist;
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (us)\n", (time * 1e-3f) / iteration);
  }
}

bool verify(int size, const float *output, const float *expected_output) {
  float error_rate = 0;
  for (int i = 0; i < size; i++) {
    if (!std::isfinite(output[i]) || !std::isfinite(expected_output[i])) {
      fprintf(stderr, "Nonfinite distance at pair %d\n", i);
      return false;
    }
    if (fabs(output[i] - expected_output[i]) > error_rate) {
      error_rate = fabs(output[i] - expected_output[i]);
    }
  }
  printf("The maximum error in distance for single precision is %f\n", error_rate); 
  return true;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    printf("Usage %s <path to city locations> <repeat>\n", argv[0]);
    return 1;
  }
  const char* filename = argv[1];
  char* repeat_end = nullptr;
  errno = 0;
  long repeat = strtol(argv[2], &repeat_end, 10);
  if (errno || repeat_end == argv[2] || *repeat_end || repeat <= 0 || repeat > INT_MAX) {
    fprintf(stderr, "Repeat must be a positive integer at most %d\n", INT_MAX);
    return 1;
  }
  int iteration = static_cast<int>(repeat);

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
  float lat, lon;

  float4* input  = (float4*) aligned_alloc(4096, N*sizeof(float4));
  float*  output = (float*) aligned_alloc(4096, N*sizeof(float));
  float*  expected_output = (float*) malloc(N*sizeof(float));
  if (!input || !output || !expected_output) {
    fprintf(stderr, "Unable to allocate distance buffers\n");
    fclose(fp);
    free(input);
    free(output);
    free(expected_output);
    return 1;
  }

  while (city < num_cities && fscanf(fp, "%f %f", &lat, &lon) == 2) {
    if (!std::isfinite(lat) || !std::isfinite(lon)) break;
    input[city].x = lat;
    input[city].y = lon;
    city++;
    if (city == num_cities) break;  
  }
  fclose(fp);
  if (city != num_cities) {
    fprintf(stderr, "Expected %d city locations, read %d\n", num_cities, city);
    free(input);
    free(output);
    free(expected_output);
    return 1;
  }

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
    float lat1 = input[i].x;
    float lon1 = input[i].y;
    float lat2 = input[i].z;
    float lon2 = input[i].w;
    expected_output[i] = distance_host(i, lat1, lon1, lat2, lon2);
  }

  distance_serial(input, output, N, iteration);

  const bool finite = verify(N, output, expected_output);

  free(input);
  free(output);
  free(expected_output);
  return finite ? 0 : 1;
}
