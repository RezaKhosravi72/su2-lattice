#ifndef RANDOM_H
#define RANDOM_H

#include <stdint.h>

/* xorshift64* generator; one independent stream per OpenMP thread. */
typedef struct {
    uint64_t s;
    char pad[56]; /* keep each thread's state on its own cache line */
} rng_state;

/* Seed through splitmix64, so nearby seeds give unrelated streams. */
void     rng_seed(rng_state *rng, uint64_t seed);
uint64_t rng_uint64(rng_state *rng);
double   rng_uniform_0_1(rng_state *rng); /* open interval (0,1), 53 bits */
double   rng_gauss(rng_state *rng);       /* standard normal (Box-Muller) */

#endif /* RANDOM_H */
