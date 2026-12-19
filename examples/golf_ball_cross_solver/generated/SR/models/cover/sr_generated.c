#include <math.h>

void sr_energy(double i1, double i2, double *w) {
  *w = 0.002849970685370537*pow(i1, 3) + 25.97585841826074*i1 - 78.004524463287224;
}

void sr_gradient(double i1, double i2, double *w1, double *w2) {
  *w1 = 0.008549912056111611*pow(i1, 2) + 25.97585841826074;
  *w2 = 0;
}
