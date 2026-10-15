#include <cmath>
#include <memory>
#include <vector>
#include <chrono>
#include <iostream>
#include <fstream>
#include <functional>
#include <algorithm>
#include <array>
#include <limits>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
// Serial repair: input/finite safety and optional untimed full-energy evidence.
#include "bude.h"

typedef std::chrono::high_resolution_clock::time_point TimePoint;

struct Params {

  size_t natlig;
  size_t natpro;
  size_t ntypes;
  size_t nposes;

  std::vector<Atom> protein;
  std::vector<Atom> ligand;
  std::vector<FFParams> forcefield;
  std::array<std::vector<float>, 6> poses;

  size_t iterations;

  //  size_t posesPerWI;
  size_t wgSize;
  std::string deckDir;

  friend std::ostream &operator<<(std::ostream &os, const Params &params) {
    os <<
      "natlig:      " << params.natlig << "\n" <<
      "natpro:      " << params.natpro << "\n" <<
      "ntypes:      " << params.ntypes << "\n" <<
      "nposes:      " << params.nposes << "\n" <<
      "iterations:  " << params.iterations << "\n" <<
      "posesPerWI:  " << NUM_TD_PER_THREAD << "\n" <<
      "wgSize:      " << params.wgSize << "\n";
    return os;
  }
};

void fasten_main(
    //    size_t posesPerWI,
    const size_t teams,
    const int block,
    const size_t ntypes,
    const size_t nposes,
    const size_t natlig,
    const size_t natpro,
    const Atom *__restrict protein_molecule,
    const Atom *__restrict ligand_molecule,
    const float *__restrict transforms_0,
    const float *__restrict transforms_1,
    const float *__restrict transforms_2,
    const float *__restrict transforms_3,
    const float *__restrict transforms_4,
    const float *__restrict transforms_5,
    const FFParams *__restrict forcefield,
    float *__restrict etotals);

double elapsedMillis( const TimePoint &start, const TimePoint &end){
  auto elapsedNs = static_cast<double>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
  return elapsedNs * 1e-6;
}

void printTimings(const Params &params, double millis) {

  // Average time per iteration
  double ms = (millis / params.iterations);
  double runtime = ms * 1e-3;

  // Compute FLOP/s
  double ops_per_wg = NUM_TD_PER_THREAD * 27 + params.natlig * (3 + NUM_TD_PER_THREAD * 18 + 
      params.natpro * (11 + NUM_TD_PER_THREAD * 30)) + NUM_TD_PER_THREAD;
  double total_ops = ops_per_wg * ((double) params.nposes / NUM_TD_PER_THREAD);
  double flops = total_ops / runtime;
  double gflops = flops / 1e9;

  double interactions = (double) params.nposes * (double) params.natlig * (double) params.natpro;
  double interactions_per_sec = interactions / runtime;

  // Print stats
  std::cout.precision(3);
  std::cout << std::fixed;
  std::cout << "- Total kernel time:    " << (millis) << " ms\n";
  std::cout << "- Average kernel time:   " << ms << " ms\n";
  std::cout << "- Interactions/s: " << (interactions_per_sec / 1e9) << " billion\n";
  std::cout << "- GFLOP/s:        " << gflops << "\n";
}

template<typename T>
std::vector<T> readNStruct(const std::string &path) {
  std::fstream s(path, std::ios::binary | std::ios::in);
  if (!s.good()) {
    throw std::invalid_argument("Bad file: " + path);
  }
  s.ignore(std::numeric_limits<std::streamsize>::max());
  auto len = s.gcount();
  if(len<=0 || len%sizeof(T))throw std::invalid_argument("Bad binary layout: "+path);
  s.clear();
  s.seekg(0, std::ios::beg);
  std::vector<T> xs(len / sizeof(T));
  s.read(reinterpret_cast<char *>(xs.data()), len);
  if(s.gcount()!=len || !s)throw std::invalid_argument("Truncated binary file: "+path);
  s.close();
  return xs;
}

Params loadParameters(const std::vector<std::string> &args) {

  Params params = {};

  // Defaults
  params.iterations = DEFAULT_ITERS;
  params.nposes = DEFAULT_NPOSES;
  params.wgSize = DEFAULT_WGSIZE;
  params.deckDir = DATA_DIR;
  //  params.posesPerWI = DEFAULT_PPWI;

  const auto readParam = [&args](size_t &current,
      const std::string &arg,
      const std::initializer_list<std::string> &matches,
      const std::function<void(std::string)> &handle) {
    if (matches.size() == 0) return false;
    if (std::find(matches.begin(), matches.end(), arg) != matches.end()) {
      if (current + 1 < args.size()) {
        current++;
        handle(args[current]);
      } else {
        std::cerr << "[";
        for (const auto &m : matches) std::cerr << m;
        std::cerr << "] specified but no value was given" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      return true;
    }
    return false;
  };

  const auto bindInt = [](const std::string &param, size_t &dest, const std::string &name) {
    try {
      size_t used=0;
      auto parsed = std::stol(param,&used);
      if (parsed <= 0 || used!=param.size()) {
        std::cerr << "positive integer required for <" << name << ">: `" << parsed << "`" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      dest = parsed;
    } catch (...) {
      std::cerr << "malformed value, integer required for <" << name << ">: `" << param << "`" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  };

  for (size_t i = 0; i < args.size(); ++i) {
    using namespace std::placeholders;
    const auto arg = args[i];
    if (readParam(i, arg, {"--iterations", "-i"}, std::bind(bindInt, _1, std::ref(params.iterations), "iterations"))) continue;
    if (readParam(i, arg, {"--numposes", "-n"}, std::bind(bindInt, _1, std::ref(params.nposes), "numposes"))) continue;
    //    if (readParam(i, arg, {"--posesperwi", "-p"}, std::bind(bindInt, _1, std::ref(params.posesPerWI), "posesperwi"))) continue;
    if (readParam(i, arg, {"--wgsize", "-w"}, std::bind(bindInt, _1, std::ref(params.wgSize), "wgsize"))) continue;
    if (readParam(i, arg, {"--deck"}, [&](const std::string &param) { params.deckDir = param; })) continue;

    if (arg == "--help" || arg == "-h") {
      std::cout << "\n";
      std::cout << "Usage: ./main [OPTIONS]\n\n"
        << "Options:\n"
        << "  -h  --help               Print this message\n"
        << "  -i  --iterations I       Repeat kernel I times (default: " << DEFAULT_ITERS << ")\n"
        << "  -n  --numposes   N       Compute energies for N poses (default: " << DEFAULT_NPOSES << ")\n"
        //                << "  -p  --poserperwi PPWI    Compute PPWI poses per work-item (default: " << DEFAULT_PPWI << ")\n"
        << "  -w  --wgsize     WGSIZE  Run with work-group size WGSIZE using nd_range, set to 0 for plain range (default: " << DEFAULT_WGSIZE << ")\n"
        << "      --deck       DECK    Use the DECK directory as input deck (default: " << DATA_DIR << ")"
        << std::endl;
      std::exit(EXIT_SUCCESS);
    }

    std::cout << "Unrecognized argument '" << arg << "' (try '--help')" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  if(params.wgSize>INT_MAX || params.wgSize>SIZE_MAX/NUM_TD_PER_THREAD)
    throw std::invalid_argument("Work-group size overflow");
  // Preserve the original Make argv without writing the nonserial source deck.
  // Only the original absent sibling path is aliased to its MD5-verified copy.
  if(params.deckDir=="../minibude-sycl/data/bm1") {
    std::ifstream original(params.deckDir+FILE_LIGAND,std::ios::binary);
    if(!original)params.deckDir="data/bm1";
  }
  params.ligand = readNStruct<Atom>(params.deckDir + FILE_LIGAND);
  params.natlig = params.ligand.size();

  params.protein = readNStruct<Atom>(params.deckDir + FILE_PROTEIN);
  params.natpro = params.protein.size();

  params.forcefield = readNStruct<FFParams>(params.deckDir + FILE_FORCEFIELD);
  params.ntypes = params.forcefield.size();
  if(params.ntypes>64)throw std::invalid_argument("Original OMP forcefield limit is64");
  for(const auto &p:params.forcefield)
    if(!std::isfinite(p.radius)||p.radius<=0||!std::isfinite(p.hphb)||!std::isfinite(p.elsc))
      throw std::invalid_argument("Invalid forcefield parameters");
  for(const auto &a:params.ligand)
    if(a.type<0 || size_t(a.type)>=params.ntypes || !std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(a.z))
      throw std::invalid_argument("Invalid ligand atom");
  for(const auto &a:params.protein)
    if(a.type<0 || size_t(a.type)>=params.ntypes || !std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(a.z))
      throw std::invalid_argument("Invalid protein atom");

  auto poses = readNStruct<float>(params.deckDir + FILE_POSES);
  if (poses.size()%6 || poses.size() / 6 != params.nposes) {
    throw std::invalid_argument("Bad poses: " + std::to_string(poses.size()));
  }
  for(float x:poses)if(!std::isfinite(x))throw std::invalid_argument("Nonfinite pose transform");

  for (size_t i = 0; i < 6; ++i) {
    params.poses[i].resize(params.nposes);
    std::copy(
        std::next(poses.cbegin(), i * params.nposes),
        std::next(poses.cbegin(), i * params.nposes + params.nposes),
        params.poses[i].begin());

  }

  return params;
}

static void dumpEnergies(const char *phase,const std::vector<float>&energies) {
  const char *prefix=std::getenv("MINIBUDE_ENERGY_DUMP");if(!prefix)return;
  std::string path=std::string(prefix)+"."+phase+".bin";
  FILE *f=std::fopen(path.c_str(),"wb");
  if(!f)throw std::runtime_error("Cannot open energy evidence: "+path);
  bool ok=std::fwrite(energies.data(),sizeof(float),energies.size(),f)==energies.size();
  if(std::fclose(f)||!ok)throw std::runtime_error("Cannot write energy evidence");
}

std::vector<float> runKernel(Params params) {

  std::vector<float> energies(params.nposes);

  Atom *protein = params.protein.data();
  Atom *ligand = params.ligand.data();
  float *transforms_0 = params.poses[0].data();
  float *transforms_1 = params.poses[1].data();
  float *transforms_2 = params.poses[2].data();
  float *transforms_3 = params.poses[3].data();
  float *transforms_4 = params.poses[4].data();
  float *transforms_5 = params.poses[5].data();
  FFParams *forcefield = params.forcefield.data();
  float *results = energies.data();

{
  size_t global = ceil((params.nposes) / static_cast<double> (NUM_TD_PER_THREAD));
  size_t teams = ceil(static_cast<double> (global) / params.wgSize);
  int block = params.wgSize;

  // warmup
  fasten_main (
      teams,
      block,
      params.ntypes,
      params.nposes,
      params.natlig,
      params.natpro,
      protein,
      ligand,
      transforms_0,
      transforms_1,
      transforms_2,
      transforms_3,
      transforms_4,
      transforms_5,
      forcefield,
      results);

  dumpEnergies("warmup",energies); // Outside original timed region.
  auto kernelStart = std::chrono::high_resolution_clock::now();

  for (size_t i = 0; i < params.iterations; ++i) {
    fasten_main(
        teams,
        block,
        params.ntypes,
        params.nposes,
        params.natlig,
        params.natpro,
        protein,
        ligand,
        transforms_0,
        transforms_1,
        transforms_2,
        transforms_3,
        transforms_4,
        transforms_5,
        forcefield,
        results);
  }

  auto kernelEnd = std::chrono::high_resolution_clock::now();

  dumpEnergies("final",energies); // Outside original timed region.

  printTimings(params, elapsedMillis(kernelStart, kernelEnd));

}

  return energies;
}

int main(int argc, char *argv[]) try {

  auto args = std::vector<std::string>(argv + 1, argv + argc);
  auto params = loadParameters(args);

  std::cout << "Poses     : " << params.nposes << std::endl;
  std::cout << "Iterations: " << params.iterations << std::endl;
  std::cout << "Ligands   : " << params.natlig << std::endl;
  std::cout << "Proteins  : " << params.natpro << std::endl;
  std::cout << "Deck      : " << params.deckDir << std::endl;
  std::cout << "Types     : " << params.ntypes << std::endl;
  std::cout << "WG        : " << params.wgSize << std::endl;
  auto energies = runKernel(params);

#ifdef DUMP
  // Keep the output format consistent with the original version
  FILE *output = fopen("result.out", "w+");
  if(!output)throw std::runtime_error("Cannot open result.out");

  printf("\nEnergies\n");
  for (size_t i = 0; i < params.nposes; i++) {
    fprintf(output, "%7.2f\n", energies[i]);
    if (i < 16)
      printf("%7.2f\n", energies[i]);
  }
  fclose(output);
#endif

  // Validate energies
  std::ifstream refEnergies(params.deckDir + FILE_REF_ENERGIES);
  size_t nRefPoses = params.nposes;
  if (params.nposes > REF_NPOSES) {
    std::cout << "Only validating the first " << REF_NPOSES << " poses.\n";
    nRefPoses = REF_NPOSES;
  }

  std::string line;
  float maxdiff = 0.0f;
  for(float value:energies)if(!std::isfinite(value))throw std::runtime_error("Nonfinite pose energy");
  for (size_t i = 0; i < nRefPoses; i++) {
    if (!std::getline(refEnergies, line)) {
      throw std::logic_error("ran out of ref energies lines to verify");
    }
    float e = std::stof(line);
    if(!std::isfinite(e))throw std::runtime_error("Nonfinite reference energy");
    if (std::fabs(e) < 1.f && std::fabs(energies[i]) < 1.f) continue;

    float diff = std::fabs(e - energies[i]) / e;
    if (diff > maxdiff) maxdiff = diff;
  }
  std::cout << "Largest difference was " <<
    std::setprecision(3) << (100 * maxdiff) << "%.\n\n"; 
  // Expect numbers to be accurate to 2 decimal places
  refEnergies.close();

  return 0;
} catch(const std::exception &e) {
  std::cerr<<"MiniBUDE error: "<<e.what()<<std::endl;return 1;
}
