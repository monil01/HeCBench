#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <errno.h>
#include <limits.h>
#include "linear.h"
#include "state_io.h"

extern int cpu_offset;

/* Read file */
static void create_dataset(linear_param_t * params, data_t * dataset) {
  FILE *ptr_file = fopen(params->filename, "r");
  if (ptr_file == NULL) {
    perror("Failed to load dataset file");
    exit(1);
  }

  char *token;
  char buf[1024];

  for (size_t i = 0; i < params->size; i++) {
    if (!fgets(buf, sizeof(buf), ptr_file)) {
      fprintf(stderr, "Dataset has too few rows\n"); exit(1);
    }
    token = strtok(buf, "\t");
    if (!token) { fprintf(stderr, "Malformed dataset row\n"); exit(1); }
    char *end;
    errno = 0;
    double x = strtod(token, &end);
    if (end == token || *end || errno || !isfinite(x)) {
      fprintf(stderr, "Invalid dataset x\n"); exit(1);
    }
    dataset[i].x = x;
    token = strtok(NULL, "\t");
    if (!token) { fprintf(stderr, "Malformed dataset row\n"); exit(1); }
    errno = 0;
    double y = strtod(token, &end);
    while (*end == '\n' || *end == '\r' || *end == ' ') ++end;
    if (end == token || *end || errno || !isfinite(y)) {
      fprintf(stderr, "Invalid dataset y\n"); exit(1);
    }
    dataset[i].y = y;
    if (!isfinite(dataset[i].x) || !isfinite(dataset[i].y)) {
      fprintf(stderr, "Dataset exceeds FP32 range\n"); exit(1);
    }
  }

  fclose(ptr_file);
}

static void temperature_regression(results_t * results, int repeat) {
  linear_param_t params;
  params.repeat = repeat;
  params.filename = TEMP_FILENAME;
  params.size = TEMP_SIZE;
  params.wg_size = TEMP_WORKGROUP_SIZE;
  params.wg_count = TEMP_WORKGROUP_NBR;

  data_t *dataset = (data_t*) malloc (sizeof(data_t) * params.size);
  if (!dataset) { perror("Dataset allocation"); exit(1); }
  create_dataset(&params, dataset);

  results->parallelized.ktime = 0;

  parallelized_regression(&params, dataset, &results->parallelized);
  iterative_regression(&params, dataset, &results->iterative);
  const float coefficients[4] = {results->parallelized.a0,
    results->parallelized.a1, results->iterative.a0, results->iterative.a1};
  dump_stage("coefficients", NULL, 0, 4, coefficients);

  free(dataset);
}

static void print_results(results_t * results) {
  PRINT_RESULT("Parallelized", results->parallelized);
  PRINT_RESULT("Iterative", results->iterative);
}

static void write_results(results_t * results, const char * restricts) {
  FILE* file = fopen(RESULT_FILENAME, restricts);
  if (!file) { perror("Failed to write results file"); exit(1); }
  WRITE_RESULT(file, results->parallelized);
  WRITE_RESULT(file, results->iterative);
  if (ferror(file) || fclose(file)) {
    fprintf(stderr, "Failed to flush results file\n"); exit(1);
  }
}

int main(int argc, char* argv[]) {
  results_t results = {{0}};
  if (argc != 3) {
    printf("Usage: %s <repeat> <cpu offset>\n", argv[0]);
    printf("Device execution only when cpu offset is 0\n");
    printf("Host execution only when cpu offset is 100\n");
    exit(1);
  }

  char *parse_end;
  errno = 0;
  long parsed = strtol(argv[1], &parse_end, 10);
  if (errno || parse_end == argv[1] || *parse_end || parsed < 1 || parsed > INT_MAX) {
    fprintf(stderr, "Invalid positive repeat\n"); return 1;
  }
  int repeat = parsed;
  errno = 0;
  parsed = strtol(argv[2], &parse_end, 10);
  if (errno || parse_end == argv[2] || *parse_end || parsed < 0 || parsed > 100) {
    fprintf(stderr, "Invalid CPU offset (0..100)\n"); return 1;
  }
  cpu_offset = parsed;
  printf("CPU offset: %d\n", cpu_offset);

  auto start = std::chrono::steady_clock::now();

  temperature_regression(&results, repeat);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Total execution time: %lf ms\n", time * 1e-6);

  printf("Average kernel execution time: %lf us\n",
         results.parallelized.ktime * 1e-3 / repeat);

  write_results(&results, "a");

  printf("\n> TEMPERATURE REGRESSION (%d)\n\n", TEMP_SIZE);
  print_results(&results);

  return 0;
}
