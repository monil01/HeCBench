// Independent top-down spatial partition and double-precision mathematical
// oracle. The production code inserts leaves into a descending-index tree;
// this reference partitions complete sets recursively and sums leaf moments.
#define BH_ACCURACY
#include "main.cpp"
#include <memory>
#include <string>

struct RefNode {
  int body = -1, population = 0;
  double mass = 0, x = 0, y = 0, z = 0;
  std::array<std::unique_ptr<RefNode>, 8> children;
};

static std::unique_ptr<RefNode> partition(const std::vector<Vec>& p,
    const std::vector<int>& ids, float cx, float cy, float cz, float radius, int depth) {
  if (depth > maxdepth) throw std::runtime_error("oracle tree depth exceeded");
  auto node = std::make_unique<RefNode>();
  node->population = int(ids.size());
  for (int id : ids) {
    node->mass += p[id].w;
    node->x += double(p[id].x)*p[id].w;
    node->y += double(p[id].y)*p[id].w;
    node->z += double(p[id].z)*p[id].w;
  }
  node->x /= node->mass; node->y /= node->mass; node->z /= node->mass;
  if (ids.size() == 1) { node->body = ids[0]; return node; }
  std::array<std::vector<int>, 8> bins;
  for (int id : ids) {
    const int oct = (p[id].x > cx) + 2*(p[id].y > cy) + 4*(p[id].z > cz);
    bins[oct].push_back(id);
  }
  const float half = radius*0.5f;
  for (int oct = 0; oct < 8; ++oct) if (!bins[oct].empty()) {
    node->children[oct] = partition(p, bins[oct], cx+((oct&1)?half:-half),
        cy+((oct&2)?half:-half), cz+((oct&4)?half:-half), half, depth+1);
  }
  return node;
}

static void ordered_leaves(const RefNode& node, std::vector<int>& order) {
  if (node.body >= 0) { order.push_back(node.body); return; }
  for (const auto& ch : node.children) if (ch) ordered_leaves(*ch, order);
}

struct DVec { double x = 0, y = 0, z = 0; };
static void ref_visit(const RefNode& node, int depth, double width,
    const std::vector<Vec>& p, const std::vector<int>& ids,
    std::vector<DVec>& acc) {
  bool accept = true;
  for (int id : ids) {
    const double dx = node.x-p[id].x, dy = node.y-p[id].y, dz = node.z-p[id].z;
    if (dx*dx+dy*dy+dz*dz+epssq < width*width*itolsq+epssq) accept = false;
  }
  if (node.body >= 0 || accept) {
    for (size_t k = 0; k < ids.size(); ++k) {
      const Vec b = p[ids[k]];
      const double dx = node.x-b.x, dy = node.y-b.y, dz = node.z-b.z;
      const double dist = dx*dx+dy*dy+dz*dz+epssq;
      const double factor = node.mass / (dist*std::sqrt(dist));
      acc[k].x += dx*factor; acc[k].y += dy*factor; acc[k].z += dz*factor;
    }
  } else {
    for (const auto& ch : node.children) if (ch) ref_visit(*ch, depth+1, width*0.5, p, ids, acc);
  }
}

static size_t comparisons = 0;
static double worst = 0;
static void close(double actual, double expected, const char* stage) {
  const double normalized = std::abs(actual-expected)/std::max(1., std::abs(expected));
  worst = std::max(worst, normalized); ++comparisons;
  if (!std::isfinite(actual) || !std::isfinite(expected) || normalized > 1e-3) {
    std::fprintf(stderr, "FAIL %s actual=%.12g expected=%.12g normalized=%.12g\n", stage, actual, expected, normalized);
    throw std::runtime_error("accuracy failure");
  }
}

static void check_initialization(const Simulation& s) {
  uint64_t seed = 7;
  auto random = [&seed]() {
    const double value = double(seed) / 2147483648.;
    seed = (seed*1103515245+12345)%2147483648ULL;
    return value;
  };
  const double scale_r = 3*std::acos(-1.)/16, scale_v = std::sqrt(1/scale_r);
  for (int i = 0; i < s.bodies; ++i) {
    const double r = 1/std::sqrt(std::pow(random()*0.999, -2./3.)-1);
    double xyz[3], norm;
    do {
      norm = 0;
      for (double& q : xyz) { q = 2*random()-1; norm += q*q; }
    } while (norm > 1);
    const double factor = scale_r*r/std::sqrt(norm);
    close(s.p[i].x, float(xyz[0]*factor), "initial x");
    close(s.p[i].y, float(xyz[1]*factor), "initial y");
    close(s.p[i].z, float(xyz[2]*factor), "initial z");
    close(s.p[i].w, float(1.f/s.bodies), "mass");
    double speed, reject;
    do { speed = random(); reject = random()*0.1; }
    while (reject > speed*speed*std::pow(1-speed*speed, 3.5));
    speed *= std::sqrt(2/std::sqrt(1+r*r));
    do {
      norm = 0;
      for (double& q : xyz) { q = 2*random()-1; norm += q*q; }
    } while (norm > 1);
    const double vf = scale_v*speed/std::sqrt(norm);
    close(s.v[i].x, float(xyz[0]*vf), "initial vx");
    close(s.v[i].y, float(xyz[1]*vf), "initial vy");
    close(s.a[i].w, float(xyz[2]*vf), "initial vz");
  }
}

static void check(int n, int steps) {
  Simulation s(n);
  check_initialization(s);
  for (int t = 0; t < steps; ++t) {
    const auto before_p = s.p;
    const auto before_v = s.v;
    const auto before_a = s.a;
    s.bounding_box();
    const Vec center = s.p[s.root];
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = i;
    // Force a root cell even for one body, matching the source.
    std::unique_ptr<RefNode> ref;
    if (n == 1) {
      ref = std::make_unique<RefNode>();
      ref->children[0] = partition(before_p, ids, center.x, center.y, center.z, s.radius, 0);
      ref->mass = before_p[0].w; ref->population = 1;
    } else ref = partition(before_p, ids, center.x, center.y, center.z, s.radius, 0);
    s.clear_children(); s.build_tree(); s.clear_summary(); s.summarize(); s.sort_bodies();
    if (s.count[s.root] != n) throw std::runtime_error("root count mismatch");
    close(s.p[s.root].w, ref->mass, "root mass");
    if (n > 1) {
      close(s.p[s.root].x, ref->x, "root center x");
      close(s.p[s.root].y, ref->y, "root center y");
      close(s.p[s.root].z, ref->z, "root center z");
    }
    std::vector<int> order;
    ordered_leaves(*ref, order);
    if (order != s.sorted) throw std::runtime_error("octant order mismatch");
    std::vector<DVec> expected(n);
    for (int base = 0; base < n; base += group_size) {
      std::vector<int> group(order.begin()+base, order.begin()+std::min(n,base+group_size));
      std::vector<DVec> sums(group.size());
      for (const auto& ch : ref->children) if (ch) ref_visit(*ch, 0, double(s.radius)*2, before_p, group, sums);
      for (size_t k = 0; k < group.size(); ++k) expected[group[k]] = sums[k];
    }
    // A single group contains every body for n <= 32: all occupied cells
    // must be opened. Check against a third formulation, symmetric direct
    // pair interactions, independent of either tree representation.
    if (n <= group_size) {
      std::vector<DVec> direct(n);
      for (int i = 0; i < n; ++i) for (int j = i+1; j < n; ++j) {
        const double dx = double(before_p[j].x)-before_p[i].x;
        const double dy = double(before_p[j].y)-before_p[i].y;
        const double dz = double(before_p[j].z)-before_p[i].z;
        const double r2 = dx*dx+dy*dy+dz*dz+epssq;
        const double inv = 1/(r2*std::sqrt(r2));
        direct[i].x += dx*before_p[j].w*inv;
        direct[i].y += dy*before_p[j].w*inv;
        direct[i].z += dz*before_p[j].w*inv;
        direct[j].x -= dx*before_p[i].w*inv;
        direct[j].y -= dy*before_p[i].w*inv;
        direct[j].z -= dz*before_p[i].w*inv;
      }
      for (int i = 0; i < n; ++i) {
        close(expected[i].x, direct[i].x, "pairwise reference x");
        close(expected[i].y, direct[i].y, "pairwise reference y");
        close(expected[i].z, direct[i].z, "pairwise reference z");
      }
    }
    s.forces();
    for (int i = 0; i < n; ++i) {
      close(s.a[i].x, expected[i].x, "force x");
      close(s.a[i].y, expected[i].y, "force y");
      close(s.a[i].z, expected[i].z, "force z");
    }
    s.integrate();
    for (int i = 0; i < n; ++i) {
      const double ax[3] = {expected[i].x, expected[i].y, expected[i].z};
      const double olda[3] = {before_a[i].x, before_a[i].y, before_a[i].z};
      const double oldv[3] = {before_v[i].x, before_v[i].y, before_a[i].w};
      const double oldp[3] = {before_p[i].x, before_p[i].y, before_p[i].z};
      const double pos[3] = {s.p[i].x, s.p[i].y, s.p[i].z};
      const double vel[3] = {s.v[i].x, s.v[i].y, s.a[i].w};
      for (int k = 0; k < 3; ++k) {
        const double corrected = oldv[k] + (t > 0 ? (ax[k]-olda[k])*halfdt : 0);
        close(pos[k], oldp[k]+(corrected+ax[k]*halfdt)*dt, "integrated position");
        close(vel[k], corrected+ax[k]*dt, "integrated velocity");
      }
    }
  }
  std::printf("PASS independent partition oracle %d bodies %d steps\n", n, steps);
}

int main(int argc, char** argv) {
  try {
    if (argc == 3) check(std::atoi(argv[1]), std::atoi(argv[2]));
    else { check(1, 3); check(2, 5); check(31, 10); check(32, 10); check(33, 10); check(300, 30); }
    std::printf("PASS %zu comparisons, max normalized error %.9g, tolerance 1e-3\n", comparisons, worst);
  } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
