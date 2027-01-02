#include <math.h>
#include <stdlib.h>
#include <omp.h>
#include "update.h"

/* ------------------------------------------------------------------ */
/* Staples                                                             */
/* ------------------------------------------------------------------ */
su2 compute_staple(const lattice *lat, int x, int mu)
{
    su2 S = {0.0, 0.0, 0.0, 0.0};
    const int xpm = lat->neigh[x][mu][0];                     /* x + mu */

    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        const int xpn  = lat->neigh[x][nu][0];                 /* x + nu      */
        const int xmn  = lat->neigh[x][nu][1];                 /* x - nu      */
        const int xpmn = lat->neigh[xpm][nu][1];               /* x + mu - nu */

        /* forward:  U_nu(x+mu) U_mu(x+nu)^+ U_nu(x)^+ */
        su2 f = su2_mul(su2_mul(lat->U[4 * xpm + nu], su2_adj(lat->U[4 * xpn + mu])),
                        su2_adj(lat->U[4 * x + nu]));
        /* backward: U_nu(x+mu-nu)^+ U_mu(x-nu)^+ U_nu(x-nu) */
        su2 b = su2_mul(su2_mul(su2_adj(lat->U[4 * xpmn + nu]), su2_adj(lat->U[4 * xmn + mu])),
                        lat->U[4 * xmn + nu]);
        S = su2_add(S, su2_add(f, b));
    }
    return S;
}

/* Random SU(2) element close to 1: rotation by an angle in (-eps/2, eps/2) about a random axis.
   R and R^+ are equally likely, so the Metropolis proposal is symmetric. */
static su2 random_su2_near_one(rng_state *rng, double eps)
{
    double alpha = eps * (rng_uniform_0_1(rng) - 0.5);
    double c = cos(alpha), s = sin(alpha);
    double z = 2.0 * rng_uniform_0_1(rng) - 1.0;
    double phi = 2.0 * M_PI * rng_uniform_0_1(rng);
    double r = sqrt(1.0 - z * z);
    return (su2){c, s * r * cos(phi), s * r * sin(phi), s * z};
}

/* ------------------------------------------------------------------ */
/* Updates. Links in one direction mu on one parity never share a      */
/* staple, so they can be updated simultaneously by different threads. */
/* ------------------------------------------------------------------ */
double metropolis_sweep(lattice *lat, rng_state *rngs, double beta, double eps, int hits)
{
    const int half = lat->V / 2;
    long accepted = 0;

    #pragma omp parallel reduction(+:accepted)
    {
        rng_state *rng = &rngs[omp_get_thread_num()];
        for (int mu = 0; mu < 4; mu++)
        for (int p = 0; p < 2; p++) {
            #pragma omp for schedule(static)
            for (int i = 0; i < half; i++) {
                const int x = lat->sites[p][i];
                const su2 S = compute_staple(lat, x, mu);
                su2 U = lat->U[4 * x + mu];
                for (int h = 0; h < hits; h++) {
                    su2 Unew = su2_mul(random_su2_near_one(rng, eps), U);
                    double dS = -0.5 * beta * (su2_trace(su2_mul(Unew, S)) - su2_trace(su2_mul(U, S)));
                    if (dS <= 0.0 || rng_uniform_0_1(rng) < exp(-dS)) {
                        U = Unew;
                        accepted++;
                    }
                }
                lat->U[4 * x + mu] = su2_normalize(U);
            } /* implicit barrier */
        }
    }
    return (double)accepted / (4.0 * lat->V * hits);
}

void heatbath_sweep(lattice *lat, rng_state *rngs, double beta)
{
    const int half = lat->V / 2;

    #pragma omp parallel
    {
        rng_state *rng = &rngs[omp_get_thread_num()];
        for (int mu = 0; mu < 4; mu++)
        for (int p = 0; p < 2; p++) {
            #pragma omp for schedule(static)
            for (int i = 0; i < half; i++) {
                const int x = lat->sites[p][i];
                const su2 S = compute_staple(lat, x, mu);
                const double k = sqrt(su2_det(S));
                const su2 Shat = k > 0.0 ? su2_scale(S, 1.0 / k) : su2_identity();

                /* Creutz: sample a0 with density sqrt(1 - a0^2) exp(beta k a0) on [-1, 1] */
                const double bk = beta * k;
                if (bk < 1e-10) {            /* beta = 0: the local distribution is the Haar measure */
                    su2 g = {rng_gauss(rng), rng_gauss(rng), rng_gauss(rng), rng_gauss(rng)};
                    lat->U[4 * x + mu] = su2_normalize(g);
                    continue;
                }
                const double emin = exp(-2.0 * bk);
                double a0, r;
                do {
                    const double u = rng_uniform_0_1(rng);
                    a0 = 1.0 + log(u + (1.0 - u) * emin) / bk;
                    r = rng_uniform_0_1(rng);
                } while (r * r > 1.0 - a0 * a0);

                /* isotropic vector part on the sphere of radius sqrt(1 - a0^2) */
                const double rad = sqrt(1.0 - a0 * a0);
                const double z = 2.0 * rng_uniform_0_1(rng) - 1.0;
                const double phi = 2.0 * M_PI * rng_uniform_0_1(rng);
                const double s = sqrt(1.0 - z * z);
                const su2 X = {a0, rad * s * cos(phi), rad * s * sin(phi), rad * z};

                /* X is distributed as U Shat, so U = X Shat^+ */
                lat->U[4 * x + mu] = su2_normalize(su2_mul(X, su2_adj(Shat)));
            }
        }
    }
}

void overrelax_sweep(lattice *lat)
{
    const int half = lat->V / 2;

    #pragma omp parallel
    for (int mu = 0; mu < 4; mu++)
    for (int p = 0; p < 2; p++) {
        #pragma omp for schedule(static)
        for (int i = 0; i < half; i++) {
            const int x = lat->sites[p][i];
            const su2 S = compute_staple(lat, x, mu);
            const double k = sqrt(su2_det(S));
            if (k < 1e-12) continue;
            const su2 Sh = su2_adj(su2_scale(S, 1.0 / k));    /* W = Shat^+ */
            /* U -> W U^+ W leaves Re Tr(U S) unchanged: zero action change, large step */
            lat->U[4 * x + mu] = su2_normalize(su2_mul(su2_mul(Sh, su2_adj(lat->U[4 * x + mu])), Sh));
        }
    }
}

/* ------------------------------------------------------------------ */
/* Observables                                                         */
/* ------------------------------------------------------------------ */
double measure_plaquette(const lattice *lat)
{
    const int V = lat->V;
    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (int x = 0; x < V; x++)
        for (int mu = 0; mu < 4; mu++)
            for (int nu = mu + 1; nu < 4; nu++) {
                const int xpm = lat->neigh[x][mu][0];
                const int xpn = lat->neigh[x][nu][0];
                su2 P = su2_mul(su2_mul(lat->U[4 * x + mu], lat->U[4 * xpm + nu]),
                                su2_mul(su2_adj(lat->U[4 * xpn + mu]), su2_adj(lat->U[4 * x + nu])));
                sum += 0.5 * su2_trace(P);
            }
    return sum / (6.0 * V);
}

void polyakov_field(const lattice *lat, double *L)
{
    const int Ns = lat->Ns, Nt = lat->Nt, Ns3 = Ns * Ns * Ns;

    #pragma omp parallel for schedule(static)
    for (int s3 = 0; s3 < Ns3; s3++) {
        const int x = s3 / (Ns * Ns), y = (s3 / Ns) % Ns, z = s3 % Ns;
        su2 W = su2_identity();
        for (int t = 0; t < Nt; t++)
            W = su2_mul(W, lat->U[4 * site_index(x, y, z, t, Ns, Nt) + 3]);
        L[s3] = 0.5 * su2_trace(W);
    }
}

double polyakov_loop(const lattice *lat)
{
    const int Ns3 = lat->Ns * lat->Ns * lat->Ns;
    double *L = malloc((size_t)Ns3 * sizeof *L), sum = 0.0;
    polyakov_field(lat, L);
    for (int i = 0; i < Ns3; i++) sum += L[i];
    free(L);
    return sum / Ns3;
}

/* ------------------------------------------------------------------ */
/* Statistics                                                          */
/* ------------------------------------------------------------------ */
void binned_mean_error(const double *O, int n, int block, double *mean, double *err)
{
    const int nb = n / block;
    double m = 0.0;
    for (int i = 0; i < nb * block; i++) m += O[i];
    m /= nb * block;

    double var = 0.0;
    for (int b = 0; b < nb; b++) {
        double bm = 0.0;
        for (int j = 0; j < block; j++) bm += O[b * block + j];
        bm /= block;
        var += (bm - m) * (bm - m);
    }
    *mean = m;
    *err = nb > 1 ? sqrt(var / ((double)nb * (nb - 1))) : 0.0;
}

double tau_int(const double *O, int n)
{
    double m = 0.0, c0 = 0.0;
    for (int i = 0; i < n; i++) m += O[i];
    m /= n;
    for (int i = 0; i < n; i++) c0 += (O[i] - m) * (O[i] - m);
    c0 /= n;
    if (c0 == 0.0) return 0.5;

    double tau = 0.5;
    for (int W = 1; W < n / 2; W++) {
        double c = 0.0;
        for (int i = 0; i < n - W; i++) c += (O[i] - m) * (O[i + W] - m);
        tau += c / ((n - W) * c0);
        if (W >= 6.0 * tau) break;  /* Madras-Sokal automatic window, c = 6 */
    }
    return tau;
}
