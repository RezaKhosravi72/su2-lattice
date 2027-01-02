#include <stdio.h>
#include <stdlib.h>
#include "lattice.h"

int site_index(int x, int y, int z, int t, int Ns, int Nt)
{
    return ((x * Ns + y) * Ns + z) * Nt + t;
}

static int mod(int x, int n) { return (x % n + n) % n; }

void lattice_init(lattice *lat, int Ns, int Nt)
{
    if (Ns < 2 || Nt < 2 || Ns % 2 || Nt % 2) {
        fprintf(stderr, "Ns and Nt must be even and >= 2 (checkerboard)\n");
        exit(EXIT_FAILURE);
    }
    lat->Ns = Ns;
    lat->Nt = Nt;
    lat->V  = Ns * Ns * Ns * Nt;

    lat->U        = malloc((size_t)lat->V * 4 * sizeof *lat->U);
    lat->neigh    = malloc((size_t)lat->V * sizeof *lat->neigh);
    lat->sites[0] = malloc((size_t)lat->V / 2 * sizeof(int));
    lat->sites[1] = malloc((size_t)lat->V / 2 * sizeof(int));
    if (!lat->U || !lat->neigh || !lat->sites[0] || !lat->sites[1]) {
        fprintf(stderr, "Allocation failed\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < 4 * lat->V; i++) lat->U[i] = su2_identity();

    int n[2] = {0, 0};
    for (int x = 0; x < Ns; x++)
    for (int y = 0; y < Ns; y++)
    for (int z = 0; z < Ns; z++)
    for (int t = 0; t < Nt; t++) {
        int s = site_index(x, y, z, t, Ns, Nt);
        lat->neigh[s][0][0] = site_index(mod(x + 1, Ns), y, z, t, Ns, Nt);
        lat->neigh[s][0][1] = site_index(mod(x - 1, Ns), y, z, t, Ns, Nt);
        lat->neigh[s][1][0] = site_index(x, mod(y + 1, Ns), z, t, Ns, Nt);
        lat->neigh[s][1][1] = site_index(x, mod(y - 1, Ns), z, t, Ns, Nt);
        lat->neigh[s][2][0] = site_index(x, y, mod(z + 1, Ns), t, Ns, Nt);
        lat->neigh[s][2][1] = site_index(x, y, mod(z - 1, Ns), t, Ns, Nt);
        lat->neigh[s][3][0] = site_index(x, y, z, mod(t + 1, Nt), Ns, Nt);
        lat->neigh[s][3][1] = site_index(x, y, z, mod(t - 1, Nt), Ns, Nt);
        int p = (x + y + z + t) & 1;
        lat->sites[p][n[p]++] = s;
    }
}

void lattice_randomize(lattice *lat, rng_state *rng)
{
    for (int i = 0; i < 4 * lat->V; i++) {
        su2 g = {rng_gauss(rng), rng_gauss(rng), rng_gauss(rng), rng_gauss(rng)};
        lat->U[i] = su2_normalize(g); /* normalised 4D Gaussian = Haar measure on S^3 */
    }
}

void lattice_free(lattice *lat)
{
    free(lat->U);
    free(lat->neigh);
    free(lat->sites[0]);
    free(lat->sites[1]);
}
