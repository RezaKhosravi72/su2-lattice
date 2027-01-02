#include <math.h>
#include "random.h"

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void rng_seed(rng_state *rng, uint64_t seed)
{
    uint64_t x = seed;
    rng->s = splitmix64(&x);
    if (rng->s == 0) rng->s = 0x9E3779B97F4A7C15ULL; /* xorshift needs a non-zero state */
}

uint64_t rng_uint64(rng_state *rng)
{
    uint64_t x = rng->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->s = x;
    return x * 2685821657736338717ULL;
}

double rng_uniform_0_1(rng_state *rng)
{
    uint64_t u = rng_uint64(rng) >> 11;              /* top 53 bits */
    return (u + 0.5) * (1.0 / 9007199254740992.0);   /* strictly inside (0,1) */
}

double rng_gauss(rng_state *rng)
{
    double u1 = rng_uniform_0_1(rng), u2 = rng_uniform_0_1(rng);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}
