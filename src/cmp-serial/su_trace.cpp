////////////////////////////////////////////////////////////////////////////////
/**
 * @file su.cpp
 * @date 2017-03-05
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#include "su_trace.hpp"
#include "log.hpp"

#include <cassert>
#include <cstdlib>
#include <cmath>
#include <cstring>

////////////////////////////////////////////////////////////////////////////////

su_trace::su_trace(int ns): _ns(ns), _data(ns) {
}

////////////////////////////////////////////////////////////////////////////////

bool su_trace::fgettr(std::ifstream& file) {
  static_assert(sizeof(int) == 4 && sizeof(short) == 2 && sizeof(float) == 4,
                "SU requires 32-bit int/float and 16-bit short");
  if (SU_HEADER_SIZE != 240) LOG(FAIL, "Unsupported SU header ABI");
  file.read((char*)this, SU_HEADER_SIZE);
  if (file.gcount() == 0 && file.eof()) return false;
  if (file.gcount() != SU_HEADER_SIZE || !file) LOG(FAIL, "Truncated SU header");
  if (_ns == 0 || _dt == 0) LOG(FAIL, "SU requires positive ns and dt");

  this->_data.resize(this->_ns);

  if(!file.read((char*)this->_data.data(), this->_ns * sizeof(float))) {
    LOG(FAIL, "Bad input data");
    return false;
  }

  for (float sample: _data) if (!std::isfinite(sample)) LOG(FAIL, "Nonfinite SU sample");
  return true;
}

////////////////////////////////////////////////////////////////////////////////

void su_trace::fputtr(std::ofstream& file) {
  assert(file);

  file.exceptions(std::ofstream::failbit | std::ofstream::badbit);

  try {
    file.write((char*)this, SU_HEADER_SIZE);
    file.write((char*)this->_data.data(), this->_ns * sizeof(float));
  } catch(const std::ios_base::failure& fail) {
    LOG(FAIL, fail.what());
  }
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::halfoffset() {
  float hx = (float)(this->_gx - this->_sx) * 0.5;
  float hy = (float)(this->_gy - this->_sy) * 0.5;
  return std::sqrt(hx * hx + hy * hy);
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::halfoffset_x() {
  return this->fscalco() * (this->_gx - this->_sx) * 0.5;
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::halfoffset_y() {
  return this->fscalco() * (this->_gy - this->_sy) * 0.5;
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::fscalco() const {
	if (this->_scalco == 0) return 1;
	if (this->_scalco > 0 ) return this->_scalco;

	return 1.0f / this->_scalco;
}

////////////////////////////////////////////////////////////////////////////////

su_trace& su_trace::operator=(const su_trace& other) = default;
////////////////////////////////////////////////////////////////////////////////
