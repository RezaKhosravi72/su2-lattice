/* Unit and physics checks: run with `make test`. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "lattice.h"
#include "update.h"

static int fails = 0;
#define CHECK(cond, ...) do { int ok_ = (cond); printf("  [%s] ", ok_ ? "PASS" : "FAIL"); printf(__VA_ARGS__); printf("\n"); if (!ok_) fails++; } while (0)

static su2 haar(rng_state *r) { return su2_normalize((su2){rng_gauss(r), rng_gauss(r), rng_gauss(r), rng_gauss(r)}); }
static double dist(su2 A, su2 B) { return sqrt(su2_det(su2_add(A, su2_scale(B, -1.0)))); }

/* Total Wilson action S = beta * sum_p (1 - (1/2) Re Tr U_p) */
static double total_action(const lattice *lat, double beta) { return beta * 6.0 * lat->V * (1.0 - measure_plaquette(lat)); }

int main(void)
{
    rng_state rng; rng_seed(&rng, 42);

    printf("SU(2) algebra\n");
    double e_assoc = 0, e_det = 0, e_inv = 0;
    for (int i = 0; i < 1000; i++) {
        su2 A = haar(&rng), B = haar(&rng), C = haar(&rng);
        e_assoc = fmax(e_assoc, dist(su2_mul(su2_mul(A, B), C), su2_mul(A, su2_mul(B, C))));
        e_det   = fmax(e_det, fabs(su2_det(su2_mul(A, B)) - 1.0));
        e_inv   = fmax(e_inv, dist(su2_mul(A, su2_adj(A)), su2_identity()));
    }
    CHECK(e_assoc < 1e-14, "associativity          max err %.1e", e_assoc);
    CHECK(e_det   < 1e-14, "det(AB) = 1            max err %.1e", e_det);
    CHECK(e_inv   < 1e-14, "A A^+ = 1              max err %.1e", e_inv);

    lattice lat; lattice_init(&lat, 4, 4);
    int nt = omp_get_max_threads();
    rng_state *rngs = malloc((size_t)nt * sizeof *rngs);   /* one stream per OpenMP thread */
    for (int i = 0; i < nt; i++) rng_seed(&rngs[i], 7 + (uint64_t)i);

    printf("Lattice\n");
    CHECK(fabs(measure_plaquette(&lat) - 1.0) < 1e-15 && fabs(polyakov_loop(&lat) - 1.0) < 1e-15, "cold start: <P> = 1, <L> = 1  (%.15f, %.15f)", measure_plaquette(&lat), polyakov_loop(&lat));
    lattice_randomize(&lat, &rng);
    CHECK(fabs(measure_plaquette(&lat)) < 0.05, "hot start: <P> ~ 0  (%.4f)", measure_plaquette(&lat));

    /* Gauge invariance: U_mu(x) -> g(x) U_mu(x) g(x+mu)^+ */
    double P0 = measure_plaquette(&lat), L0 = polyakov_loop(&lat);
    su2 *g = malloc((size_t)lat.V * sizeof *g);
    for (int x = 0; x < lat.V; x++) g[x] = haar(&rng);
    for (int x = 0; x < lat.V; x++)
        for (int mu = 0; mu < 4; mu++)
            lat.U[4 * x + mu] = su2_mul(su2_mul(g[x], lat.U[4 * x + mu]), su2_adj(g[lat.neigh[x][mu][0]]));
    free(g);
    CHECK(fabs(measure_plaquette(&lat) - P0) < 1e-13, "gauge invariance of <P>   err %.1e", fabs(measure_plaquette(&lat) - P0));
    CHECK(fabs(polyakov_loop(&lat) - L0) < 1e-13,     "gauge invariance of <L>   err %.1e", fabs(polyakov_loop(&lat) - L0));

    /* Staple: the local action change must equal the change of the total action */
    printf("Staple and updates\n");
    double beta = 2.3, e_st = 0;
    for (int i = 0; i < 200; i++) {
        int x = (int)(rng_uniform_0_1(&rng) * lat.V), mu = (int)(rng_uniform_0_1(&rng) * 4);
        su2 S = compute_staple(&lat, x, mu), Uold = lat.U[4 * x + mu], Unew = haar(&rng);
        double Sa = total_action(&lat, beta);
        lat.U[4 * x + mu] = Unew;
        double dS_total = total_action(&lat, beta) - Sa;
        double dS_local = -0.5 * beta * (su2_trace(su2_mul(Unew, S)) - su2_trace(su2_mul(Uold, S)));
        e_st = fmax(e_st, fabs(dS_total - dS_local));
    }
    CHECK(e_st < 1e-9, "dS(staple) = dS(total)   max err %.1e", e_st);

    /* Overrelaxation is microcanonical */
    double Sa = total_action(&lat, beta);
    overrelax_sweep(&lat);
    CHECK(fabs(total_action(&lat, beta) - Sa) < 1e-8, "overrelaxation keeps S   err %.1e", fabs(total_action(&lat, beta) - Sa));

    /* Heatbath equilibrium vs strong coupling: <P> = I2(b)/I1(b) + O(b^5); at beta = 0.5: 0.1237 */
    lattice_free(&lat);
    lattice_init(&lat, 6, 6);
    for (int i = 0; i < 100; i++) heatbath_sweep(&lat, rngs, 0.5);
    double s = 0; int n = 400;
    for (int i = 0; i < n; i++) { heatbath_sweep(&lat, rngs, 0.5); s += measure_plaquette(&lat); }
    CHECK(fabs(s / n - 0.1237) < 0.002, "heatbath beta=0.5: <P> = %.4f  (strong coupling 0.1237)", s / n);

    /* Metropolis and heatbath agree at beta = 2.3 (reference <P> = 0.6024) */
    double ph = 0, pm = 0;
    lattice_free(&lat);
    lattice_init(&lat, 8, 8);
    for (int i = 0; i < 200; i++) heatbath_sweep(&lat, rngs, 2.3);
    for (int i = 0; i < n; i++) { heatbath_sweep(&lat, rngs, 2.3); ph += measure_plaquette(&lat) / n; }
    lattice_free(&lat);
    lattice_init(&lat, 8, 8);
    for (int i = 0; i < 400; i++) metropolis_sweep(&lat, rngs, 2.3, 1.0, 4);
    for (int i = 0; i < n; i++) { metropolis_sweep(&lat, rngs, 2.3, 1.0, 4); pm += measure_plaquette(&lat) / n; }
    CHECK(fabs(ph - 0.6024) < 0.003 && fabs(pm - 0.6024) < 0.003,
          "beta=2.3: heatbath %.4f, Metropolis %.4f  (literature 0.6024)", ph, pm);

    lattice_free(&lat);
    free(rngs);
    printf(fails ? "\n%d check(s) FAILED\n" : "\nAll checks passed\n", fails);
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
