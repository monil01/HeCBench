// Copyright © 2019 Intel Corporation
// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
namespace common {
using Duration=std::chrono::duration<double>;
class MyTimer {
  std::chrono::steady_clock::time_point start;
public:
  MyTimer():start(std::chrono::steady_clock::now()){}
  Duration elapsed(){return std::chrono::duration_cast<Duration>(std::chrono::steady_clock::now()-start);}
};
}
