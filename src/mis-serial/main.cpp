#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "graph.h"

static const unsigned char in = 0xfe;
static const unsigned char out = 0;

static unsigned int hash_value(unsigned int val) {
  val = ((val >> 16) ^ val) * 0x45d9f3b;
  val = ((val >> 16) ^ val) * 0x45d9f3b;
  return (val >> 16) ^ val;
}

static void computeMIS(int repeat, int nodes, int edges, const int* nidx,
                       const int* nlist, unsigned char* nstat) {
  auto start = std::chrono::high_resolution_clock::now();
  const float avg = (float)edges / nodes;
  const float scaledavg = ((in / 2) - 1) * avg;

  for (int n = 0; n < repeat; n++) {
    for (int i = 0; i < nodes; i++) {
      unsigned char val = in;
      const int degree = nidx[i + 1] - nidx[i];
      if (degree > 0) {
        float x = degree - (hash_value(i) * 0.00000000023283064365386962890625f);
        int res = int(scaledavg / (avg + x));
        val = (unsigned char)((res + res) | 1);
      }
      nstat[i] = val;
    }

    int missing;
    do {
      missing = 0;
      for (int v = 0; v < nodes; v++) {
        const unsigned char nv = nstat[v];
        if (nv & 1) {
          int i = nidx[v];
          while ((i < nidx[v + 1]) &&
                 ((nv > nstat[nlist[i]]) || ((nv == nstat[nlist[i]]) && (v > nlist[i])))) {
            i++;
          }
          if (i < nidx[v + 1]) {
            missing = 1;
          } else {
            for (int j = nidx[v]; j < nidx[v + 1]; j++) {
              nstat[nlist[j]] = out;
            }
            nstat[v] = in;
          }
        }
      }
    } while (missing != 0);
  }

  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_seconds = end - start;
  float runtime = (float)elapsed_seconds.count() / repeat;
  std::printf("compute time: %.6f s\n", runtime);
  std::printf("throughput: %.6f Mnodes/s\n", nodes * 0.000001 / runtime);
  std::printf("throughput: %.6f Medges/s\n", edges * 0.000001 / runtime);
}

int main(int argc, char** argv) {
  std::printf("ECL-MIS v1.3 (%s)\n", __FILE__);
  std::printf("Copyright 2017-2020 Texas State University\n");
  if (argc != 3) {
    std::fprintf(stderr, "USAGE: %s <input_file_name> <repeat>\n\n", argv[0]);
    return 1;
  }

  ECLgraph g = readECLgraph(argv[1]);
  std::printf("configuration: %d nodes and %d edges (%s)\n", g.nodes, g.edges, argv[1]);
  std::printf("average degree: %.2f edges per node\n", 1.0 * g.edges / g.nodes);
  unsigned char* nstatus = (unsigned char*)std::malloc(g.nodes * sizeof(nstatus[0]));
  if (!nstatus) {
    std::fprintf(stderr, "ERROR: could not allocate nstatus\n\n");
    freeECLgraph(g);
    return 1;
  }

  computeMIS(std::atoi(argv[2]), g.nodes, g.edges, g.nindex, g.nlist, nstatus);
  bool ok = true;
  for (int v = 0; v < g.nodes; v++) {
    if ((nstatus[v] != in) && (nstatus[v] != out)) {
      std::fprintf(stderr, "ERROR: found unprocessed node in graph\n\n");
      ok = false;
      break;
    }
    if (nstatus[v] == in) {
      for (int i = g.nindex[v]; i < g.nindex[v + 1]; i++) {
        if (nstatus[g.nlist[i]] == in) {
          std::fprintf(stderr, "ERROR: found adjacent nodes in MIS\n\n");
          ok = false;
          break;
        }
      }
    } else {
      int flag = 0;
      for (int i = g.nindex[v]; i < g.nindex[v + 1]; i++) {
        if (nstatus[g.nlist[i]] == in) flag = 1;
      }
      if (flag == 0) {
        std::fprintf(stderr, "ERROR: set is not maximal\n\n");
        ok = false;
        break;
      }
    }
    if (!ok) break;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(nstatus);
  freeECLgraph(g);
  return ok ? 0 : 1;
}
