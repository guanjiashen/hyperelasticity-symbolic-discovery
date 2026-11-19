#include <math.h>

void sr_energy(double i1, double i2, double *w) {
  *w = 0.0008213151972804808*pow(i1, 3) + 7.485819903635214*i1 - 22.479635221232215;
}

void sr_gradient(double i1, double i2, double *w1, double *w2) {
  *w1 = 0.0024639455918414424*pow(i1, 2) + 7.485819903635214;
  *w2 = 0;
}
