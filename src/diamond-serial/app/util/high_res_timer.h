/****
DIAMOND protein aligner
Copyright (C) 2013-2017 Benjamin Buchfink <buchfink@gmail.com>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
****/

// Serial adaptation: monotonic, measured CPU time.
#ifndef DIAMOND_HIGH_RES_TIMER_H
#define DIAMOND_HIGH_RES_TIMER_H
#include <chrono>
#include <cstdint>
struct High_res_timer {
    High_res_timer() : start_(std::chrono::steady_clock::now()) {}
    uint64_t get() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start_).count();
    }
    uint64_t nanoseconds() const { return get(); }
    double microseconds() const { return get()/1000.0; }
private:
    std::chrono::steady_clock::time_point start_;
};
#endif
