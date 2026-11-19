#ifndef SR_GENERATED_H
#define SR_GENERATED_H
#ifdef __cplusplus
extern "C" {
#endif
void sr_energy(double i1, double i2, double *w);
void sr_gradient(double i1, double i2, double *w1, double *w2);
void sr_hessian(double i1, double i2, double *w11, double *w12, double *w22);
#ifdef __cplusplus
}
#endif
#endif
