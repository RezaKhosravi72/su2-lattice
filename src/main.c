/*
 * su2 — Monte Carlo simulation of 4D SU(2) lattice gauge theory (Wilson action).
 *
 *   ./su2 --algo heatbath --Ns 8 --Nt 4 --beta 2.3 --meas 2000 --out run.dat
 *
 * Writes one line per measurement:  sweep  plaquette  polyakov  acceptance
 * and prints a summary (means, binned errors, autocorrelation times).
 */
#include <getopt.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lattice.h"
#include "update.h"

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --algo   heatbath|metropolis  update algorithm         (heatbath)\n"
        "  --Ns N   spatial extent (even)                           (8)\n"
        "  --Nt N   temporal extent (even)                          (4)\n"
        "  --beta B inverse coupling 4/g^2                          (2.3)\n"
        "  --therm  thermalisation sweeps                           (200)\n"
        "  --meas   number of measurements                          (1000)\n"
        "  --skip   sweeps between measurements                     (1)\n"
        "  --or     overrelaxation sweeps per update sweep          (0)\n"
        "  --eps    Metropolis step size                            (1.0)\n"
        "  --hits   Metropolis hits per link                        (1)\n"
        "  --hot    start from random links (default: cold, U = 1)\n"
        "  --seed   RNG seed                                        (1)\n"
        "  --threads number of OpenMP threads                       (all)\n"
        "  --out    time-series file                                (none)\n"
        "  --dump-poly FILE  write the final local Polyakov loop field L(x,y,z)\n",
        prog);
}

int main(int argc, char **argv)
{
    const char *algo = "heatbath", *outfile = NULL, *polyfile = NULL;
    int Ns = 8, Nt = 4, therm = 200, meas = 1000, skip = 1, nor = 0, hits = 1, hot = 0;
    int threads = omp_get_max_threads();
    double beta = 2.3, eps = 1.0;
    unsigned long long seed = 1;

    static struct option opts[] = {
        {"algo", 1, 0, 'a'}, {"Ns", 1, 0, 's'},   {"Nt", 1, 0, 't'},     {"beta", 1, 0, 'b'},
        {"therm", 1, 0, 'T'}, {"meas", 1, 0, 'm'}, {"skip", 1, 0, 'k'},  {"or", 1, 0, 'o'},
        {"eps", 1, 0, 'e'},  {"hits", 1, 0, 'H'},  {"hot", 0, 0, 'h'},   {"seed", 1, 0, 'S'},
        {"threads", 1, 0, 'j'}, {"out", 1, 0, 'O'}, {"dump-poly", 1, 0, 'P'}, {"help", 0, 0, '?'},
        {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
        switch (c) {
        case 'a': algo = optarg; break;
        case 's': Ns = atoi(optarg); break;
        case 't': Nt = atoi(optarg); break;
        case 'b': beta = atof(optarg); break;
        case 'T': therm = atoi(optarg); break;
        case 'm': meas = atoi(optarg); break;
        case 'k': skip = atoi(optarg); break;
        case 'o': nor = atoi(optarg); break;
        case 'e': eps = atof(optarg); break;
        case 'H': hits = atoi(optarg); break;
        case 'h': hot = 1; break;
        case 'S': seed = strtoull(optarg, NULL, 10); break;
        case 'j': threads = atoi(optarg); break;
        case 'O': outfile = optarg; break;
        case 'P': polyfile = optarg; break;
        default: usage(argv[0]); return EXIT_FAILURE;
        }
    }
    const int use_mc = strcmp(algo, "metropolis") == 0;
    if (!use_mc && strcmp(algo, "heatbath") != 0) { usage(argv[0]); return EXIT_FAILURE; }
    if (meas < 1 || skip < 1 || threads < 1 || hits < 1 || nor < 0) { usage(argv[0]); return EXIT_FAILURE; }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    lattice lat;
    lattice_init(&lat, Ns, Nt);
    rng_state *rngs = malloc((size_t)threads * sizeof *rngs);
    for (int i = 0; i < threads; i++) rng_seed(&rngs[i], seed * 1000003ULL + (unsigned long long)i);
    if (hot) lattice_randomize(&lat, &rngs[0]);

    double acc = 1.0, t_upd = 0.0;
    #define SWEEP() do { double t_ = omp_get_wtime(); \
        if (use_mc) acc = metropolis_sweep(&lat, rngs, beta, eps, hits); \
        else        heatbath_sweep(&lat, rngs, beta); \
        for (int r = 0; r < nor; r++) overrelax_sweep(&lat); \
        t_upd += omp_get_wtime() - t_; } while (0)

    for (int i = 0; i < therm; i++) SWEEP();
    t_upd = 0.0; /* time only the update sweeps of the measurement phase */

    double *P = malloc((size_t)meas * sizeof *P), *L = malloc((size_t)meas * sizeof *L);
    double *A = malloc((size_t)meas * sizeof *A);
    FILE *f = NULL;
    if (outfile) {
        f = fopen(outfile, "w");
        if (!f) { perror(outfile); return EXIT_FAILURE; }
        fprintf(f, "# algo=%s Ns=%d Nt=%d beta=%.6f therm=%d skip=%d or=%d eps=%.4f hits=%d start=%s seed=%llu threads=%d\n",
                algo, Ns, Nt, beta, therm, skip, nor, eps, hits, hot ? "hot" : "cold", seed, threads);
        fprintf(f, "# sweep plaquette polyakov acceptance\n");
    }

    for (int m = 0; m < meas; m++) {
        for (int k = 0; k < skip; k++) SWEEP();
        P[m] = measure_plaquette(&lat);
        L[m] = polyakov_loop(&lat);
        A[m] = acc;
        if (f) fprintf(f, "%d %.12f %.12f %.6f\n", therm + (m + 1) * skip, P[m], L[m], A[m]);
    }
    const double nsweeps = (double)meas * skip * (1 + nor);
    if (f) fclose(f);

    if (polyfile) {
        const int Ns3 = Ns * Ns * Ns;
        double *Lx = malloc((size_t)Ns3 * sizeof *Lx);
        polyakov_field(&lat, Lx);
        FILE *g = fopen(polyfile, "w");
        if (!g) { perror(polyfile); return EXIT_FAILURE; }
        fprintf(g, "# local Polyakov loop L(x,y,z), Ns=%d Nt=%d beta=%.6f, index = (x*Ns + y)*Ns + z\n", Ns, Nt, beta);
        for (int i = 0; i < Ns3; i++) fprintf(g, "%.10f\n", Lx[i]);
        fclose(g);
        free(Lx);
    }

    double *absL = malloc((size_t)meas * sizeof *absL);
    for (int m = 0; m < meas; m++) absL[m] = fabs(L[m]);
    double pm, pe, lm, le, am = 0.0;
    int block = meas >= 20 ? meas / 20 : 1;
    binned_mean_error(P, meas, block, &pm, &pe);
    binned_mean_error(absL, meas, block, &lm, &le);
    for (int m = 0; m < meas; m++) am += A[m] / meas;

    printf("SU(2) %s  %d^3 x %d  beta = %.4f  threads = %d\n", algo, Ns, Nt, beta, threads);
    printf("  <P>    = %.6f +- %.6f   tau_int = %.2f\n", pm, pe, tau_int(P, meas));
    printf("  <|L|>  = %.6f +- %.6f   tau_int = %.2f\n", lm, le, tau_int(absL, meas));
    if (use_mc) printf("  acceptance = %.3f\n", am);
    printf("  time/sweep = %.3f ms  (%.1f ns per link update, measurements excluded)\n",
           1e3 * t_upd / nsweeps, 1e9 * t_upd / (nsweeps * 4.0 * lat.V));

    free(P); free(L); free(A); free(absL); free(rngs);
    lattice_free(&lat);
    return EXIT_SUCCESS;
}
