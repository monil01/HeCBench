//blackScholesAnalyticEngine.cpp
//Functions for running black scholes using the analytic engine (from Quantlib) on the GPU

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <errno.h>
#include <limits.h>

#define NUM_DIFF_SETTINGS 37

//needed for optionInputStruct
#include "blackScholesAnalyticEngineStructs.h"

//needed for the kernel(s) to run on the GPU
#include "blackScholesAnalyticEngineKernels.cpp"

#include "blackScholesAnalyticEngineKernelsCpu.cpp"

// Optional full-state evidence, never inside either timed pricing region.
// Exclusive creation prevents accidentally overwriting an earlier capture.
static void captureArray(const char* name, const void* data, size_t size, size_t count)
{
  const char* directory = getenv("BLACK_SCHOLES_CAPTURE_DIR");
  if (!directory) return;
  char path[4096];
  int length = snprintf(path, sizeof(path), "%s/%s", directory, name);
  if (length < 0 || static_cast<size_t>(length) >= sizeof(path)) {
    fprintf(stderr, "Capture path too long\n");
    exit(2);
  }
  FILE* file = fopen(path, "wbx");
  if (!file) { perror(path); exit(2); }
  bool written = fwrite(data, size, count, file) == count;
  int closed = fclose(file);
  if (!written || closed != 0) { fprintf(stderr, "Capture write failed: %s\n", path); exit(2); }
}

//function to run the black scholes analytic engine on the gpu
void runBlackScholesAnalyticEngine(const int repeat)
{
  int numberOfSamples = 50000000;
  {
    int numVals = numberOfSamples;//nSamplesArray[numTime];

    optionInputStruct* values = new optionInputStruct[numVals];

    for (int numOption = 0; numOption < numVals; numOption++)
    {
      if ((numOption % NUM_DIFF_SETTINGS) == 0)
      {
        optionInputStruct currVal = { CALL,  40.00,  42.00, 0.08, 0.04, 0.75, 0.35,  5.0975, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 1)
      {
        optionInputStruct currVal = { CALL, 100.00,  90.00, 0.10, 0.10, 0.10, 0.15,  0.0205, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 2)
      {
        optionInputStruct currVal = { CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15,  1.8734, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 3)
      {
        optionInputStruct currVal = { CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15,  9.9413, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 4)
      {
        optionInputStruct currVal = { CALL, 100.00,  90.00, 0.10, 0.10, 0.10, 0.25,  0.3150, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 5)
      {
        optionInputStruct currVal = { CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25,  3.1217, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 6)
      {
        optionInputStruct currVal = { CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 10.3556, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 7)
      {
        optionInputStruct currVal =  { CALL, 100.00,  90.00, 0.10, 0.10, 0.10, 0.35,  0.9474, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 8)
      {
        optionInputStruct currVal = { CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35,  4.3693, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 9)
      {
        optionInputStruct currVal = { CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 11.1381, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 10)
      {
        optionInputStruct currVal =  { CALL, 100.00,  90.00, 0.10, 0.10, 0.50, 0.15,  0.8069, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 11)
      {
        optionInputStruct currVal =  { CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15,  4.0232, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 12)
      {
        optionInputStruct currVal =  { CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 10.5769, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 13)
      {
        optionInputStruct currVal =   { CALL, 100.00,  90.00, 0.10, 0.10, 0.50, 0.25,  2.7026, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 14)
      {
        optionInputStruct currVal =   { CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25,  6.6997, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 15)
      {
        optionInputStruct currVal =   { CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 12.7857, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 16)
      {
        optionInputStruct currVal =   { CALL, 100.00,  90.00, 0.10, 0.10, 0.50, 0.35,  4.9329, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 17)
      {
        optionInputStruct currVal =  { CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35,  9.3679, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 18)
      {
        optionInputStruct currVal = { CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 15.3086, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 19)
      {
        optionInputStruct currVal =  { PUT,  100.00,  90.00, 0.10, 0.10, 0.10, 0.15,  9.9210, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 20)
      {
        optionInputStruct currVal =   { PUT,  100.00, 100.00, 0.10, 0.10, 0.10, 0.15,  1.8734, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 21)
      {
        optionInputStruct currVal =   { PUT,  100.00, 110.00, 0.10, 0.10, 0.10, 0.15,  0.0408, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 22)
      {
        optionInputStruct currVal =  { PUT,  100.00,  90.00, 0.10, 0.10, 0.10, 0.25, 10.2155, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 23)
      {
        optionInputStruct currVal =   { PUT,  100.00, 100.00, 0.10, 0.10, 0.10, 0.25,  3.1217, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 24)
      {
        optionInputStruct currVal =    { PUT,  100.00, 110.00, 0.10, 0.10, 0.10, 0.25,  0.4551, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 25)
      {
        optionInputStruct currVal =  { PUT,  100.00,  90.00, 0.10, 0.10, 0.10, 0.35, 10.8479, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 26)
      {
        optionInputStruct currVal =   { PUT,  100.00, 100.00, 0.10, 0.10, 0.10, 0.35,  4.3693, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 27)
      {
        optionInputStruct currVal =  { PUT,  100.00, 110.00, 0.10, 0.10, 0.10, 0.35,  1.2376, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 28)
      {
        optionInputStruct currVal =  { PUT,  100.00,  90.00, 0.10, 0.10, 0.50, 0.15, 10.3192, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 29)
      {
        optionInputStruct currVal =   { PUT,  100.00, 100.00, 0.10, 0.10, 0.50, 0.15,  4.0232, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 30)
      {
        optionInputStruct currVal =  { PUT,  100.00, 110.00, 0.10, 0.10, 0.50, 0.15,  1.0646, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 31)
      {
        optionInputStruct currVal =  { PUT,  100.00,  90.00, 0.10, 0.10, 0.50, 0.25, 12.2149, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 32)
      {
        optionInputStruct currVal =   { PUT,  100.00, 100.00, 0.10, 0.10, 0.50, 0.25,  6.6997, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 33)
      {
        optionInputStruct currVal =   { PUT,  100.00, 110.00, 0.10, 0.10, 0.50, 0.25,  3.2734, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 34)
      {
        optionInputStruct currVal =   { PUT,  100.00,  90.00, 0.10, 0.10, 0.50, 0.35, 14.4452, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 35)
      {
        optionInputStruct currVal =  { PUT,  100.00, 100.00, 0.10, 0.10, 0.50, 0.35,  9.3679, 1.0e-4};
        values[numOption] = currVal;
      }
      if ((numOption % NUM_DIFF_SETTINGS) == 36)
      {
        optionInputStruct currVal =   { PUT,  100.00, 110.00, 0.10, 0.10, 0.50, 0.35,  5.7963, 1.0e-4};
        values[numOption] = currVal;
      }
    }

    // Run GPU code

    //initialize the arrays

    //declare and allocate the input and output data on the CPU
    float* outputVals = (float*)malloc(numVals * sizeof(float));

    printf("Number of options: %d\n\n", numVals);

    double mtimeCpu, mtimeGpu, ktimeGpu;

    captureArray("inputs.bin", values, sizeof(*values), numVals);

    auto start = std::chrono::steady_clock::now();

    {
      auto kstart = std::chrono::steady_clock::now();

      for (int i = 0; i < repeat; i++) {
        for (int optionNum = 0; optionNum < numVals; optionNum++) {
          const optionInputStruct threadOption = values[optionNum];

          payoffStruct currPayoff;
          currPayoff.type = threadOption.type;
          currPayoff.strike = threadOption.strike;

          yieldTermStruct qTS;
          qTS.timeYearFraction = threadOption.t;
          qTS.forward = threadOption.q;

          yieldTermStruct rTS;
          rTS.timeYearFraction = threadOption.t;
          rTS.forward = threadOption.r;

          blackVolStruct volTS;
          volTS.timeYearFraction = threadOption.t;
          volTS.volatility = threadOption.vol;

          blackScholesMertStruct stochProcess;
          stochProcess.x0 = threadOption.spot;
          stochProcess.dividendTS = qTS;
          stochProcess.riskFreeTS = rTS;
          stochProcess.blackVolTS = volTS;

          optionStruct currOption;
          currOption.payoff = currPayoff;
          currOption.yearFractionTime = threadOption.t;
          currOption.pricingEngine = stochProcess;

          float variance = getBlackVolBlackVar(currOption.pricingEngine.blackVolTS);
          float dividendDiscount = getDiscountOnDividendYield(currOption.yearFractionTime, currOption.pricingEngine.dividendTS);
          float riskFreeDiscount = getDiscountOnRiskFreeRate(currOption.yearFractionTime, currOption.pricingEngine.riskFreeTS);
          float spot = currOption.pricingEngine.x0;

          float forwardPrice = spot * dividendDiscount / riskFreeDiscount;

          //declare the blackCalcStruct
          blackCalcStruct blackCalc;

          //initialize the calculator
          initBlackCalculator(blackCalc, currOption.payoff, forwardPrice, sqrtf(variance), riskFreeDiscount);

          //retrieve the results values
          float resultVal = getResultVal(blackCalc);

          //write the resulting value to global memory
          outputVals[optionNum] = resultVal;
        }
      }

      auto kend = std::chrono::steady_clock::now();
      ktimeGpu = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
    }

    auto end = std::chrono::steady_clock::now();
    mtimeGpu = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    printf("Run on GPU\n");
    double avg_ktimeGpu = ktimeGpu * 1e-6 / repeat;
    printf("Average kernel execution time on GPU: %f (ms)\n", avg_ktimeGpu);

    mtimeGpu = (mtimeGpu - ktimeGpu) * 1e-6 + avg_ktimeGpu;
    printf("Processing time on GPU: %f (ms)\n", mtimeGpu);

    float totResult = 0.0f;
    for (int i=0; i<numVals; i++)
    {
      totResult += outputVals[i];
    }
    printf("Summation of output prices on GPU: %f\n", totResult);
    printf("Output price at index %d on GPU: %f\n\n", numVals/2, outputVals[numVals/2]);

    captureArray("kernel.bin", outputVals, sizeof(*outputVals), numVals);

    //run on CPU
    start = std::chrono::steady_clock::now();
    for (int numOption=0; numOption < numVals; numOption++)
    {
      getOutValOptionCpu(values, outputVals, numOption, numVals);
    }
    end = std::chrono::steady_clock::now();
    mtimeCpu = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    mtimeCpu = mtimeCpu * 1e-6;

    printf("Run on CPU\n");
    printf("Processing time on CPU: %f (ms)\n", mtimeCpu);
    totResult = 0.0f;
    for (int i=0; i<numVals; i++)
    {
      totResult += outputVals[i];
    }

    printf("Summation of output prices on CPU: %f\n", totResult);
    printf("Output price at index %d on CPU: %f\n\n", numVals/2, outputVals[numVals/2]);

    printf("Speedup on GPU: %f\n", mtimeCpu / mtimeGpu);

    captureArray("cpu.bin", outputVals, sizeof(*outputVals), numVals);

    delete [] values;
    free(outputVals);
  }
}

int main( int argc, char** argv)
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  for (const char* p = argv[1]; *p; ++p) {
    if (*p < '0' || *p > '9') { fprintf(stderr, "repeat must be a positive integer\n"); return 1; }
  }
  errno = 0;
  char* end = nullptr;
  long parsed = strtol(argv[1], &end, 10);
  if (errno || end == argv[1] || *end || parsed <= 0 || parsed > INT_MAX) {
    fprintf(stderr, "repeat must be a positive integer\n");
    return 1;
  }
  const int repeat = static_cast<int>(parsed);
  runBlackScholesAnalyticEngine(repeat);
  return 0;
}
