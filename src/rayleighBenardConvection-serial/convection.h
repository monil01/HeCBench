#pragma once
#include <vector>

struct Convection {
  int m, n, rows, columns;
  float dx, dx2, omega_coefficient;
  float dt = static_cast<float>(0.000000000000005);
  float next_dt = dt;
  float frames = 0;
  float bottom_nusselt = 0;
  std::vector<float> temperature, sine_z, sine_x, eigen_inverse;
  std::vector<float> ztop, zbottom, quadrature, volume_weights;
  std::vector<float> nu_top, nu_bottom;
  std::vector<float> psi, velocity_x, velocity_z, dx_temperature;
  std::vector<float> omega, transform_buffer, y, buffer;
  std::vector<float> first, second, third, intermediate;
  Convection(int vertical, int horizontal);
  void derivative_x(const std::vector<float>& f, bool streamfunction, std::vector<float>& out) const;
  void derivative_z(const std::vector<float>& f, bool streamfunction, std::vector<float>& out) const;
  void second_x(const std::vector<float>& f, std::vector<float>& out) const;
  void second_z(const std::vector<float>& f, std::vector<float>& out) const;
  void evaluate(const std::vector<float>& f, bool update_dt, std::vector<float>& out);
  void step();
  float nusselt();
};
