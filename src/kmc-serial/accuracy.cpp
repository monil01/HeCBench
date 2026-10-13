// Closed-form two-point C-SVC optimum, independent of the SMO solver.
#define main kmc_driver_main
#include "main.cpp"
#undef main

int main()
{
  char name[] = "accuracy", input[] = "smoke.svm";
  char *args[] = {name, input};
  char filename[1024], modelname[1024];
  parse_command_line(2, args, filename, modelname);
  double positive[] = {0, 1, 0, 1};
  double negative[] = {0, -1, 0, -1};
  svm_node nodes[] = {{4, positive}, {4, negative}};
  double labels[] = {1, -1};
  prob.l = 2; prob.x = nodes; prob.y = labels;
  param.gamma = 1.0/3.0; param.C = 2.0;
  svm_problem matrix;
  setup_pkm(&matrix);
  cal_km(&matrix);
  // For y=(+1,-1), alpha1=alpha2=a. Maximize
  // 2*a - a*a*(1-k), so a=min(C,1/(1-k)), rho=0.
  const double k = exp(-8.0*static_cast<double>(static_cast<float>(param.gamma)));
  const double expected_alpha = fmin(param.C, 1.0/(1.0-k));
  param.kernel_type = PRECOMPUTED;
  svm_model *trained = svm_train(&matrix, &param);
  bool pass = trained->l == 2 && fabs(trained->rho[0]) <= 1e-3;
  for (int i = 0; i < trained->l; ++i)
    pass = pass && fabs(fabs(trained->sv_coef[0][i])-expected_alpha) <= 1e-3*fmax(1.0,expected_alpha);
  for (int i = 0; i < 2; ++i)
  {
    double decision;
    const double prediction = svm_predict_values(trained, &matrix.x[i], &decision);
    pass = pass && prediction == labels[i] && fabs(decision-labels[i]) <= 1e-3;
  }
  printf("Closed-form SVM accuracy %s: alpha=%.17g, rho=%.17g\n",
         pass ? "PASS" : "FAIL", expected_alpha, trained->rho[0]);
  svm_free_and_destroy_model(&trained);
  free_pkm(&matrix);
  svm_destroy_param(&param);
  return pass ? 0 : 1;
}
