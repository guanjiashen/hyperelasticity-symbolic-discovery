#include <math.h>

void sr_energy(double i1, double i2, double *w) {
  *w = 0.002588358*pow(i1, 3) - 0.020052730801374596*pow(i1, 2) - 0.0067918804*i1*i2 + 0.20516601*i1 + 0.05261859035586748*i2 - 0.60163796625523108;
}

void sr_gradient(double i1, double i2, double *w1, double *w2) {
  *w1 = 0.007765074*pow(i1, 2) - 0.040105461602749192*i1 - 0.0067918804*i2 + 0.20516601;
  *w2 = 0.05261859035586748 - 0.0067918804*i1;
}

void sr_hessian(double i1, double i2, double *w11, double *w12, double *w22) {
  *w11 = 0.015530148*i1 - 0.040105461602749192;
  *w12 = -0.0067918804;
  *w22 = 0;
}
