// Derived from the recovered David Sanchez/Grady Wright/Greg Barnett code.
// See SOURCE_NOTICE for original attribution and provenance caveat.
#include "convection.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

static constexpr double pi = 3.1415926535897932384626433832795028841968;

Convection::Convection(int vertical, int horizontal)
    : m(vertical), n(horizontal), rows(m-2), columns(n-2),
      dx(1.f/(m-1.f)), dx2(dx*dx), omega_coefficient(-(dx2*dx2)*100000000.f) {
  if (m < 6 || n < 4) throw std::invalid_argument("grid requires M>=6 and N>=4");
  const size_t count = static_cast<size_t>(rows)*n;
  temperature.resize(count);
  sine_z.resize(static_cast<size_t>(rows)*rows);
  sine_x.resize(static_cast<size_t>(columns)*columns);
  eigen_inverse.resize(static_cast<size_t>(rows)*columns);
  ztop.resize(4*n,0); zbottom.resize(4*n,0);
  quadrature.resize(n,dx); volume_weights.resize(static_cast<size_t>(m)*n);
  quadrature[0] = quadrature[n-1] = dx/2.f;
  std::vector<float> x(n), z(rows), lambda(rows), mu(columns);
  for (int j = 0; j < n; ++j) x[j] = (j*2+0.f)/(n-1.f);
  for (int i = 1; i < m-1; ++i) z[i-1] = (i+0.f)/(m-1.f);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < n; ++j)
      temperature[static_cast<size_t>(i)*n+j] =
          1-z[i] + 0.01*std::sin(pi*z[i])*std::cos((pi/2)*x[j]);
    lambda[i] = 2.f*std::cos((i+1.f)*pi/(m-1.f))-2.f;
    for (int j = 0; j < rows; ++j)
      sine_z[static_cast<size_t>(i)*rows+j] =
          std::sqrt(2.f/(m-1.f))*std::sin(((i+1.f)*(j+1.f))*pi/(m-1.f));
  }
  for (int i = 0; i < columns; ++i) {
    mu[i] = 2.f*std::cos((i+1.f)*pi/(n-1.f))-2.f;
    for (int j = 0; j < columns; ++j)
      sine_x[static_cast<size_t>(i)*columns+j] =
          std::sqrt(2.f/(n-1.f))*std::sin(((i+1.f)*(j+1.f))*pi/(n-1.f));
  }
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < columns; ++j) {
      float eigen = lambda[i]+mu[j];
      eigen = eigen*eigen;
      eigen_inverse[static_cast<size_t>(i)*columns+j] = 1.f/eigen;
    }
  for (int j = 0; j < n; ++j) {
    ztop[j] = 1-3*dx;
    ztop[n+j] = 1-2*dx;
    ztop[2*n+j] = 1-dx;
    ztop[3*n+j] = 1;
    zbottom[n+j] = z[0];
    zbottom[2*n+j] = z[1];
    zbottom[3*n+j] = z[2];
  }
  nu_top = ztop;
  nu_bottom = zbottom;
  // Retain source quadrature's literal dimension predicates, even though
  // volume_weights is not consumed by the source computation.
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      float value = dx2/4.f;
      if (j>0 && j<m-1) value = dx2/2.f;
      if (i>0 && i<n-1) value = dx2/2.f;
      if (j>0 && j<m-1 && i>0 && i<n-1) value = dx2;
      volume_weights[static_cast<size_t>(i)*n+j] = value;
    }
  psi.assign(count,0); velocity_x.assign(count,0); velocity_z.assign(count,0);
  y.assign(count,0); dx_temperature = temperature; buffer = temperature;
  first = second = third = intermediate = temperature;
  omega.resize(static_cast<size_t>(rows)*columns);
  transform_buffer.resize(omega.size());
}

void Convection::derivative_x(const std::vector<float>& f, bool stream,
                              std::vector<float>& out) const {
  const float scale = 1.f/(2.f*dx);
  for (int i = 0; i < rows; ++i) {
    const size_t base = static_cast<size_t>(i)*n;
    for (int j = 1; j < n-1; ++j)
      out[base+j] = (f[base+j+1]-f[base+j-1])*scale;
    float left = 0, right = 0;
    if (stream) {
      left = 6.f*f[base+1];
      left += -3.f*f[base+2];
      left += (2.f/3.f)*f[base+3];
      right = -6.f*f[base+n-2];
      right += 3.f*f[base+n-3];
      right += -(2.f/3.f)*f[base+n-4];
    }
    out[base] = left*scale;
    out[base+n-1] = right*scale;
  }
}

void Convection::derivative_z(const std::vector<float>& f, bool stream,
                              std::vector<float>& out) const {
  const float scale = 1.f/(2.f*dx);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < n; ++j) {
      float value;
      if (i == 0) value = stream ? f[n+j] : f[n+j]-1.f;
      else if (i == rows-1) value = -f[static_cast<size_t>(i-1)*n+j];
      else value = f[static_cast<size_t>(i+1)*n+j]-f[static_cast<size_t>(i-1)*n+j];
      out[static_cast<size_t>(i)*n+j] = value*scale;
    }
}

void Convection::second_x(const std::vector<float>& f, std::vector<float>& out) const {
  const float scale = 1.f/dx2;
  for (int i = 0; i < rows; ++i) {
    const size_t base = static_cast<size_t>(i)*n;
    for (int j = 0; j < n; ++j) {
      float value = -2.f*f[base+j];
      if (j == 0) value += 2.f*f[base+1];
      else if (j == n-1) value += 2.f*f[base+n-2];
      else { value += f[base+j-1]; value += f[base+j+1]; }
      out[base+j] = value*scale;
    }
  }
}

void Convection::second_z(const std::vector<float>& f, std::vector<float>& out) const {
  const float scale = 1.f/dx2;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < n; ++j) {
      float value;
      if (i == 0) {
        value = -2.f*f[j]; value += f[n+j]; value += 1.f;
      } else {
        value = f[static_cast<size_t>(i-1)*n+j];
        value += -2.f*f[static_cast<size_t>(i)*n+j];
        if (i < rows-1) value += f[static_cast<size_t>(i+1)*n+j];
      }
      out[static_cast<size_t>(i)*n+j] = value*scale;
    }
}

// Plain host matrix multiplication. i/k/j traversal retains increasing-k
// float accumulation while reading a contiguous row of the right operand.
static void multiply(const std::vector<float>& a, const std::vector<float>& b,
                     std::vector<float>& c, int m, int n, int k) {
  std::fill(c.begin(),c.end(),0.f);
  for (int i = 0; i < m; ++i)
    for (int p = 0; p < k; ++p) {
      const float factor = a[static_cast<size_t>(i)*k+p];
      for (int j = 0; j < n; ++j)
        c[static_cast<size_t>(i)*n+j] += factor*b[static_cast<size_t>(p)*n+j];
    }
}

void Convection::evaluate(const std::vector<float>& f, bool update,
                          std::vector<float>& out) {
  derivative_x(f,false,dx_temperature);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < columns; ++j)
      omega[static_cast<size_t>(i)*columns+j] = dx_temperature[static_cast<size_t>(i)*n+j+1];
  multiply(sine_z,omega,transform_buffer,rows,columns,rows);
  omega.swap(transform_buffer);
  multiply(omega,sine_x,transform_buffer,rows,columns,columns);
  omega.swap(transform_buffer);
  for (size_t i = 0; i < omega.size(); ++i) omega[i] *= eigen_inverse[i];
  multiply(sine_z,omega,transform_buffer,rows,columns,rows);
  omega.swap(transform_buffer);
  multiply(omega,sine_x,transform_buffer,rows,columns,columns);
  omega.swap(transform_buffer);
  for (size_t i = 0; i < omega.size(); ++i) omega[i] *= omega_coefficient;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < columns; ++j)
      psi[static_cast<size_t>(i)*n+j+1] = omega[static_cast<size_t>(i)*columns+j];
  derivative_z(psi,true,velocity_x);
  derivative_x(psi,true,velocity_z);
  for (float& value : velocity_z) value *= -1.f;
  if (update) {
    float maximum_u = 0, maximum_v = 0;
    for (size_t i = 0; i < velocity_x.size(); ++i) {
      maximum_u = std::max(maximum_u,std::abs(velocity_x[i]));
      maximum_v = std::max(maximum_v,std::abs(velocity_z[i]));
    }
    next_dt = std::min(dx/std::max(maximum_u,maximum_v),dx2/4.f);
  }
  second_x(f,y);
  second_z(f,buffer);
  for (size_t i = 0; i < y.size(); ++i) y[i] += buffer[i];
  for (size_t i = 0; i < y.size(); ++i) {
    velocity_x[i] *= dx_temperature[i];
    y[i] += velocity_x[i];
  }
  derivative_z(f,false,velocity_x);
  for (size_t i = 0; i < y.size(); ++i) {
    velocity_x[i] *= velocity_z[i];
    y[i] += velocity_x[i];
  }
  out = y;
}

void Convection::step() {
  evaluate(temperature,true,first);
  float alpha = dt/3.f;
  for (size_t i = 0; i < temperature.size(); ++i) intermediate[i] = temperature[i]+alpha*first[i];
  evaluate(intermediate,false,second);
  alpha = 2.f*(dt/3.f);
  for (size_t i = 0; i < temperature.size(); ++i) intermediate[i] = temperature[i]+alpha*second[i];
  evaluate(intermediate,false,third);
  alpha = dt/4.f;
  for (size_t i = 0; i < temperature.size(); ++i) temperature[i] += alpha*first[i];
  alpha = 3.f*alpha;
  for (size_t i = 0; i < temperature.size(); ++i) temperature[i] += alpha*third[i];
  dt = next_dt;
  frames += dt;
}

float Convection::nusselt() {
  auto& top = nu_top;
  auto& bottom = nu_bottom;
  for (int j = 0; j < n; ++j) {
    top[j] = temperature[static_cast<size_t>(m-5)*n+j];
    top[n+j] = temperature[static_cast<size_t>(m-4)*n+j];
    top[2*n+j] = temperature[static_cast<size_t>(m-3)*n+j];
    top[3*n+j] = 0;
    bottom[j] = 1;
    for (int i = 1; i < 4; ++i) bottom[i*n+j] = temperature[static_cast<size_t>(i-1)*n+j];
  }
  for (int i = 0; i < 4*n; ++i) {
    top[i] += ztop[i]; top[i] -= 1.f;
    bottom[i] += zbottom[i]; bottom[i] -= 1.f;
  }
  const float scale = 1.f/(2.f*dx);
  float sum_top = 0, sum_bottom = 0;
  for (int j = 0; j < n; ++j) {
    float a = -(2.f/3.f)*top[j];
    a += 3.f*top[n+j]; a += -6.f*top[2*n+j]; a += (11.f/3.f)*top[3*n+j];
    a *= scale; a *= quadrature[j]; sum_top += a;
    float b = -(11.f/3.f)*bottom[j];
    b += 6.f*bottom[n+j]; b += -3.f*bottom[2*n+j]; b += (2.f/3.f)*bottom[3*n+j];
    b *= scale; b *= quadrature[j]; sum_bottom += b;
  }
  // Source computes both surfaces but intentionally returns only topsum.
  const float top_result = sum_top/(-2);
  bottom_nusselt = sum_bottom/(-2);
  return top_result;
}
