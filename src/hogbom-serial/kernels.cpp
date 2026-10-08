#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>
#include "kernels.h"
#include "timer.h"

struct Peak {
  size_t pos;
  float val;
};

struct Position {
  Position(int _x, int _y) : x(_x), y(_y) {}
  int x;
  int y;
};

static Position idxToPos(size_t idx, int width) {
  return Position((int)(idx % width), (int)(idx / width));
}

static size_t posToIdx(int width, const Position& pos) {
  return (size_t)pos.y * width + pos.x;
}

static Peak findPeak(const std::vector<float>& image) {
  Peak p;
  p.pos = 0;
  p.val = 0.0f;
  for (size_t idx = 0; idx < image.size(); idx++) {
    if (std::fabs(image[idx]) > std::fabs(p.val)) {
      p.val = image[idx];
      p.pos = idx;
    }
  }
  return p;
}

static void subtractPSF(const std::vector<float>& psf, int psfWidth,
                        std::vector<float>& residual, int residualWidth,
                        size_t peakPos, size_t psfPeakPos,
                        float absPeakVal, float gain) {
  const int rx = idxToPos(peakPos, residualWidth).x;
  const int ry = idxToPos(peakPos, residualWidth).y;
  const int px = idxToPos(psfPeakPos, psfWidth).x;
  const int py = idxToPos(psfPeakPos, psfWidth).y;
  const int diffx = rx - px;
  const int diffy = ry - px;
  const int startx = std::max(0, rx - px);
  const int starty = std::max(0, ry - py);
  const int stopx = std::min(residualWidth - 1, rx + (psfWidth - px - 1));
  const int stopy = std::min(residualWidth - 1, ry + (psfWidth - py - 1));

  for (int y = starty; y <= stopy; y++) {
    for (int x = startx; x <= stopx; x++) {
      residual[posToIdx(residualWidth, Position(x, y))] -=
          gain * absPeakVal * psf[posToIdx(psfWidth, Position(x - diffx, y - diffy))];
    }
  }
}

HogbomTest::HogbomTest() {}
HogbomTest::~HogbomTest() {}

void HogbomTest::deconvolve(const std::vector<float>& dirty,
                            const size_t dirtyWidth,
                            const std::vector<float>& psf,
                            const size_t psfWidth,
                            std::vector<float>& model,
                            std::vector<float>& residual) {
  residual = dirty;
  Peak psfPeak = findPeak(psf);
  std::cout << "Found peak of PSF: Maximum = " << psfPeak.val
            << " at location " << idxToPos(psfPeak.pos, (int)psfWidth).x << ","
            << idxToPos(psfPeak.pos, (int)psfWidth).y << std::endl;
  assert(psfPeak.pos <= psf.size());

  Stopwatch sw;
  sw.start();
  for (unsigned int i = 0; i < niters; ++i) {
    Peak peak = findPeak(residual);
    assert(peak.pos <= residual.size());
    if (std::fabs(peak.val) < threshold) {
      std::cout << "Reached stopping threshold" << std::endl;
    }
    subtractPSF(psf, (int)psfWidth, residual, (int)dirtyWidth,
                peak.pos, psfPeak.pos, peak.val, gain);
    model[peak.pos] += peak.val * gain;
  }
  const double time = sw.stop();
  std::cout << "    Time " << time << " (s) " << std::endl;
  std::cout << "    Time per cycle " << time / niters * 1000 << " (ms)" << std::endl;
  std::cout << "    Cleaning rate  " << niters / time << " (iterations per second)" << std::endl;
  std::cout << "Done" << std::endl;
}
