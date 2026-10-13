/*
   ECL-BH v4.5: Simulation of the gravitational forces in a star cluster using
   the Barnes-Hut n-body algorithm.

   Copyright (c) 2010-2020 Texas State University. All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:
 * Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
 * Neither the name of Texas State University nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 ARE DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
 DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
 ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

 Authors: Martin Burtscher and Sahar Azimi
 https://userweb.cs.txstate.edu/~burtscher/research/ECL-BH/
 Serial adaptation: explicit octree insertion and groups of 32 sorted bodies.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <vector>

struct Vec { float x, y, z, w; };
struct Vel { float x, y; };
constexpr float dt = 0.025f, halfdt = dt * 0.5f;
constexpr float epssq = 0.05 * 0.05, itolsq = 4.0f;
constexpr int group_size = 32, maxdepth = 32;

static int randx = 7;
static double drnd()
{
  const int last = randx;
  randx = (1103515245LL * randx + 12345) & 0x7fffffff;
  return double(last) / 2147483648.0;
}

struct Simulation {
  int bodies, root, bottom, step = -1;
  float radius = 0;
  std::vector<Vec> p, a;
  std::vector<Vel> v;
  std::vector<std::array<int, 8>> child;
  std::vector<int> count, start, sorted;

  explicit Simulation(int n) : bodies(n) {
    const int64_t nodes = (std::max<int64_t>(int64_t(n) * 2, 1024 * 24) + 31) & ~int64_t(31);
    if (nodes > INT32_MAX) throw std::runtime_error("node index overflow");
    root = int(nodes - 1);
    bottom = root;
    p.resize(nodes); a.resize(n); v.resize(n);
    child.resize(nodes); count.resize(nodes); start.resize(nodes); sorted.resize(n);
    randx = 7;
    const double rsc = (3 * 3.1415926535897932384626433832795) / 16;
    const double vsc = std::sqrt(1.0 / rsc);
    for (int i = 0; i < n; ++i) {
      p[i].w = 1.f / n;
      double r = 1.0 / std::sqrt(std::pow(drnd() * 0.999, -2.0/3.0) - 1.0);
      double x, y, z, sq;
      do {
        x = drnd()*2.0 - 1.0; y = drnd()*2.0 - 1.0; z = drnd()*2.0 - 1.0;
        sq = x*x + y*y + z*z;
      } while (sq > 1.0);
      double scale = rsc * r / std::sqrt(sq);
      p[i].x = x*scale; p[i].y = y*scale; p[i].z = z*scale;
      do { x = drnd(); y = drnd()*0.1; }
      while (y > x*x * std::pow(1 - x*x, 3.5));
      const double speed = x * std::sqrt(2.0 / std::sqrt(1 + r*r));
      do {
        x = drnd()*2.0 - 1.0; y = drnd()*2.0 - 1.0; z = drnd()*2.0 - 1.0;
        sq = x*x + y*y + z*z;
      } while (sq > 1.0);
      scale = vsc * speed / std::sqrt(sq);
      v[i].x = x*scale; v[i].y = y*scale; a[i].w = z*scale;
    }
  }

  static int octant(const Vec& p, float x, float y, float z) {
    return (x < p.x ? 1 : 0) | (y < p.y ? 2 : 0) | (z < p.z ? 4 : 0);
  }

  void bounding_box() {
    Vec lo = p[0], hi = p[0];
    for (int i = 1; i < bodies; ++i) {
      lo.x = std::fmin(lo.x, p[i].x); hi.x = std::fmax(hi.x, p[i].x);
      lo.y = std::fmin(lo.y, p[i].y); hi.y = std::fmax(hi.y, p[i].y);
      lo.z = std::fmin(lo.z, p[i].z); hi.z = std::fmax(hi.z, p[i].z);
    }
    radius = std::fmax(std::fmax(hi.x-lo.x, hi.y-lo.y), hi.z-lo.z) * 0.5f;
    p[root] = {(lo.x+hi.x)*0.5f, (lo.y+hi.y)*0.5f, (lo.z+hi.z)*0.5f, -1.f};
    bottom = root; start[root] = 0; child[root].fill(-1); ++step;
  }

  void clear_children() {
    for (int k = bodies; k < root; ++k) child[k].fill(-1);
  }

  void build_tree() {
    for (int i = 0; i < bodies; ++i) {
      int n = root, depth = 1;
      float r = radius * 0.5f;
      int j = octant(p[i], p[root].x, p[root].y, p[root].z);
      float x = p[root].x + ((j&1) ? r : -r);
      float y = p[root].y + ((j&2) ? r : -r);
      float z = p[root].z + ((j&4) ? r : -r);
      int ch = child[n][j];
      while (ch >= bodies) {
        n = ch; ++depth; r *= 0.5f;
        j = octant(p[i], x, y, z);
        x += (j&1) ? r : -r; y += (j&2) ? r : -r; z += (j&4) ? r : -r;
        ch = child[n][j];
      }
      if (ch < 0) { child[n][j] = i; continue; }
      const int locked_node = n, locked_slot = j, old_body = ch;
      int patch = -1;
      do {
        if (++depth > maxdepth) throw std::runtime_error("tree exceeds source MAXDEPTH");
        if (bottom <= bodies) throw std::runtime_error("tree exhausted source node capacity");
        const int cell = --bottom;
        if (patch != -1) child[n][j] = cell;
        patch = std::max(patch, cell);
        child[cell][octant(p[old_body], x, y, z)] = old_body;
        n = cell; r *= 0.5f;
        j = octant(p[i], x, y, z);
        x += (j&1) ? r : -r; y += (j&2) ? r : -r; z += (j&4) ? r : -r;
        ch = child[n][j];
      } while (ch >= 0);
      child[n][j] = i;
      child[locked_node][locked_slot] = patch;
    }
  }

  void clear_summary() {
    for (int k = bottom; k < root; ++k) { p[k].w = -1.f; start[k] = -1; }
  }

  void summarize() {
    // Descending allocation makes every cell child smaller than its parent.
    for (int k = bottom; k <= root; ++k) {
      float mass = 0, x = 0, y = 0, z = 0;
      int cnt = 0;
      for (int ch : child[k]) if (ch >= 0) {
        const Vec b = p[ch];
        mass += b.w; x += b.x*b.w; y += b.y*b.w; z += b.z*b.w;
        cnt += ch >= bodies ? count[ch] : 1;
      }
      const float inv = 1.f / mass;
      p[k] = {x*inv, y*inv, z*inv, mass}; count[k] = cnt;
    }
  }

  void sort_bodies() {
    for (int k = root; k >= bottom; --k) {
      int s = start[k], j = 0;
      for (int i = 0; i < 8; ++i) {
        const int ch = child[k][i];
        if (ch < 0) continue;
        if (i != j) { child[k][i] = -1; child[k][j] = ch; }
        ++j;
        if (ch >= bodies) { start[ch] = s; s += count[ch]; }
        else sorted[s++] = ch;
      }
    }
  }

  void forces() {
    float dq[maxdepth];
    const float width = radius * 2;
    dq[0] = width*width*itolsq;
    for (int i = 1; i < maxdepth; ++i) { dq[i] = dq[i-1]*0.25f; dq[i-1] += epssq; }
    dq[maxdepth-1] += epssq;
    for (int base = 0; base < bodies; base += group_size) {
      const int lanes = std::min(group_size, bodies-base);
      Vec acc[group_size] = {};
      int nodes[maxdepth], slots[maxdepth];
      int depth = 0; nodes[0] = root; slots[0] = 0;
      while (depth >= 0) {
        if (slots[depth] == 8) { --depth; continue; }
        const int n = child[nodes[depth]][slots[depth]++];
        if (n < 0) { --depth; continue; }
        float dx[group_size], dy[group_size], dz[group_size], dist[group_size];
        bool accept = true;
        for (int lane = 0; lane < lanes; ++lane) {
          const Vec b = p[sorted[base+lane]];
          dx[lane] = p[n].x-b.x; dy[lane] = p[n].y-b.y; dz[lane] = p[n].z-b.z;
          dist[lane] = dx[lane]*dx[lane] + (dy[lane]*dy[lane] + (dz[lane]*dz[lane] + epssq));
          if (dist[lane] < dq[depth]) accept = false;
        }
        if (n < bodies || accept) {
          for (int lane = 0; lane < lanes; ++lane) {
            float inv = 1.f / std::sqrt(dist[lane]);
            float f = p[n].w * inv * inv * inv;
            acc[lane].x += dx[lane]*f; acc[lane].y += dy[lane]*f; acc[lane].z += dz[lane]*f;
          }
        } else {
          if (++depth == maxdepth) throw std::runtime_error("force stack overflow");
          nodes[depth] = n; slots[depth] = 0;
        }
      }
      for (int lane = 0; lane < lanes; ++lane) {
        const int i = sorted[base+lane];
        if (step > 0) {
          v[i].x += (acc[lane].x-a[i].x)*halfdt;
          v[i].y += (acc[lane].y-a[i].y)*halfdt;
          a[i].w += (acc[lane].z-a[i].z)*halfdt;
        }
        a[i].x = acc[lane].x; a[i].y = acc[lane].y; a[i].z = acc[lane].z;
      }
    }
  }

  void integrate() {
    for (int i = 0; i < bodies; ++i) {
      float dx = a[i].x*halfdt, dy = a[i].y*halfdt, dz = a[i].z*halfdt;
      float hx = v[i].x+dx, hy = v[i].y+dy, hz = a[i].w+dz;
      p[i].x += hx*dt; p[i].y += hy*dt; p[i].z += hz*dt;
      v[i].x = hx+dx; v[i].y = hy+dy; a[i].w = hz+dz;
    }
  }
};

#ifndef BH_ACCURACY
int main(int argc, char** argv) {
  std::printf("ECL-BH v4.5\nCopyright (c) 2010-2020 Texas State University\n");
  if (argc != 3) { std::fprintf(stderr, "\narguments: number_of_bodies number_of_timesteps\n"); return 1; }
  const int n = std::atoi(argv[1]), steps = std::atoi(argv[2]);
  if (n < 1) { std::fprintf(stderr, "nbodies is too small: %d\n", n); return 1; }
  if (n > (1 << 30)) { std::fprintf(stderr, "nbodies is too large: %d\n", n); return 1; }
  if (steps < 0) { std::fprintf(stderr, "the number of steps should be positive: %d\n", steps); return 1; }
  std::printf("configuration: %d bodies, %d time steps\n", n, steps);
  try {
    Simulation s(n);
    const auto begin = std::chrono::steady_clock::now();
    s.step = -1;  // Source InitializationKernel is inside the timed region.
    for (int t = 0; t < steps; ++t) {
      s.bounding_box(); s.clear_children(); s.build_tree(); s.clear_summary();
      s.summarize(); s.sort_bodies(); s.forces(); s.integrate();
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    std::printf("Total kernel execution time: %.4lf s\n", seconds);
#ifdef DEBUG
    for (int i = 0; i < n; ++i) {
      std::printf("%d: %.2e %.2e %.2e\n", i, s.p[i].x, s.p[i].y, s.p[i].z);
      std::printf("%d: %.2e %.2e %.2e %.2e\n", i, s.a[i].x, s.a[i].y, s.a[i].z, s.a[i].w);
      std::printf("%d: %.2e %.2e\n", i, s.v[i].x, s.v[i].y);
    }
#endif
  } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
  return 0;
}
#endif
