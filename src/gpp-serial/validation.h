#include <cmath>

// Closed form of the supplied constant complex inputs. Sum each distinct
// Coulomb weight once; all waves and bands contribute the same rational term.
// Kernel precision, input construction and fixed iterations are unchanged.
static bool validate_gpp(int bands, int waves, int groups,
                         const CustomComplex<dataType>* actual,
                         const char* label, bool print_result = true) {
  const dataType c = dataType(0.025);
  dataType weights = 0;
  for (int group = 0; group < groups; ++group) {
    int index = (group + 1) * waves / groups;
    if (index == waves) index = waves - 1;
    weights += dataType(index * 0.025);
  }
  const dataType scale = dataType(bands) * dataType(waves) * c * c * weights;
  bool ok = true;
  for (int frequency = 0; frequency < 3; ++frequency) {
    const dataType t = dataType(frequency + 3) - c;
    const dataType denominator = t * t + c * c;
    const dataType expected_re = -2 * c * c * c / denominator * scale;
    const dataType expected_im = 2 * c * c * t / denominator * scale;
    const dataType re = actual[frequency].get_real();
    const dataType im = actual[frequency].get_imag();
    if (!std::isfinite(re) || !std::isfinite(im) ||
        std::fabs(re - expected_re) >= 0.00001 ||
        std::fabs(im - expected_im) >= 0.00001) ok = false;
  }
  if (print_result) std::printf("\n%s result: %s\n", label, ok ? "SUCCESS" : "FAILURE");
  return ok;
}
