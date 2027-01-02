#ifndef UPDATE_H
#define UPDATE_H

#include "lattice.h"
#include "random.h"
#include "su2.h"

/* Sum of the six staples of link (x, mu), so that the local action is -(beta/2) Re Tr(U_mu(x) S). */
su2 compute_staple(const lattice *lat, int x, int mu);

/* One sweep over all links; checkerboard + OpenMP, one RNG stream per thread. */
double metropolis_sweep(lattice *lat, rng_state *rngs, double beta, double eps, int hits); /* returns acceptance */
void   heatbath_sweep(lattice *lat, rng_state *rngs, double beta);                         /* Creutz heatbath */
void   overrelax_sweep(lattice *lat);                                                      /* microcanonical reflection */

/* Observables */
double measure_plaquette(const lattice *lat);           /* <(1/2) Re Tr U_p>, average over 6V plaquettes */
double polyakov_loop(const lattice *lat);               /* spatial average of (1/2) Tr prod_t U_4(x,t) */
void   polyakov_field(const lattice *lat, double *L);   /* local L(x), Ns^3 values */

/* Statistics */
void   binned_mean_error(const double *O, int n, int block, double *mean, double *err);
double tau_int(const double *O, int n);                 /* integrated autocorrelation time, Madras-Sokal window */

#endif /* UPDATE_H */
