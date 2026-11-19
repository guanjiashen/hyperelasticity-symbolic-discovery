#include <math.h>

void sr_energy(double i1, double i2, double *w) {
  *w = 0.01679225654297866*pow(i1, 2) - 1.1407400035997406*i1/pow(i2, 3) - 0.024381419597947873;
}

void sr_gradient(double i1, double i2, double *w1, double *w2) {
  const double sr_inv0 = 1.0/i2;
  *w1 = 0.03358451308595732*i1 - 1.1407400035997406*pow(sr_inv0, 3);
  *w2 = 3.4222200107992218*i1*pow(sr_inv0, 4);
}

void sr_hessian(double i1, double i2, double *w11, double *w12, double *w22) {
  const double sr_inv0 = 1.0/i2;
  *w11 = 0.03358451308595732;
  *w12 = 3.4222200107992218*pow(sr_inv0, 4);
  *w22 = -13.688880043196887*i1*pow(sr_inv0, 5);
}
