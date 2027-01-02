#ifndef LATTICE_H
#define LATTICE_H

#include "su2.h"
#include "random.h"

/* 4D periodic lattice Ns^3 x Nt; link U_mu(x) stored at U[4*x + mu], mu = 3 is time. */
typedef struct {
    int Ns, Nt, V;
    su2 *U;
    int (*neigh)[4][2];  /* neigh[x][mu][0] = x + mu, neigh[x][mu][1] = x - mu */
    int *sites[2];       /* even / odd sites (checkerboard), V/2 each */
} lattice;

int  site_index(int x, int y, int z, int t, int Ns, int Nt);
void lattice_init(lattice *lat, int Ns, int Nt);       /* cold start, U = 1 */
void lattice_randomize(lattice *lat, rng_state *rng);  /* hot start, Haar-random U */
void lattice_free(lattice *lat);

#endif /* LATTICE_H */
