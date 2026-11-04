#include <assert.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

struct AssertionFailure { int gid; };

static void testKernel(const int numTeams, const int numThreads, int N)
{
  // CUDA reports a device assertion to its caller at synchronization.
  // A serial exception preserves that recoverable launch error, allowing
  // the host test to verify it without terminating the entire program.
  for (int team = 0; team < numTeams; ++team)
    for (int thread = 0; thread < numThreads; ++thread) {
      int gid = team * numThreads + thread;
      if (!(gid < N)) throw AssertionFailure{gid};
    }
}

static void perfKernel(const int numTeams, const int numThreads)
{
  for (int team = 0; team < numTeams; team++) {
    for (int thread = 0; thread < numThreads; thread++) {
      int gid = team * numThreads + thread;
      assert(gid <= numThreads * numTeams);
      int s = 0;
      for (int n = 1; n <= gid; n++) {
        s++;
        assert(s <= gid);
      }
    }
  }
}

static void perfKernel2(const int numTeams, const int numThreads)
{
  for (int team = 0; team < numTeams; team++) {
    for (int thread = 0; thread < numThreads; thread++) {
      int gid = team * numThreads + thread;
      int s = 0;
      for (int n = 1; n <= gid; n++) {
        s++;
        assert(s <= gid);
      }
    }
  }
}

static bool runPerf()
{
  const int Nblocks = 1000;
  const int Nthreads = 256;

  std::printf("\nLaunch kernel to evaluate the impact of assertion on performance \n");

  std::printf("Each thread in the kernel executes threadID + 1 assertions\n");
  auto start = std::chrono::steady_clock::now();
  perfKernel(Nblocks, Nthreads);
  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<float> time = end - start;
  std::printf("Kernel time : %f\n", time.count());

  std::printf("Each thread in the kernel executes threadID assertions\n");
  start = std::chrono::steady_clock::now();
  perfKernel2(Nblocks, Nthreads);
  end = std::chrono::steady_clock::now();
  time = end - start;
  std::printf("Kernel time : %f\n", time.count());

  return true;
}

static bool runTest()
{
  const int Nblocks = 2;
  const int Nthreads = 32;

  std::printf("\nLaunch kernel to generate assertion failures\n");
  std::printf("\n-- Begin assert output\n\n");
  bool expectedAssertion = false;
  try {
    testKernel(Nblocks, Nthreads, 60);
  } catch (const AssertionFailure& error) {
    expectedAssertion = error.gid >= 60 && error.gid < Nblocks * Nthreads;
  }
  std::printf("\n-- End assert output\n\n");
  return expectedAssertion;
}

int main()
{
  runPerf();
  bool testResult = runTest();

  std::printf("Test assert completed, returned %s\n",
              testResult ? "OK" : "ERROR!");
  std::printf("%s\n", testResult ? "PASS" : "FAIL");

  return testResult ? EXIT_SUCCESS : EXIT_FAILURE;
}
