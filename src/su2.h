#ifndef SU2_H
#define SU2_H

#include <math.h>

/*
 * SU(2) element as a unit quaternion:
 *     U = a0 I + i (a1 s1 + a2 s2 + a3 s3),   a0^2 + a1^2 + a2^2 + a3^2 = 1.
 * Sums of SU(2) matrices (staples) stay of this form with det = k^2 >= 0,
 * so the same struct holds them.
 */
typedef struct {
    double a0, a1, a2, a3;
} su2;

static inline su2 su2_identity(void) { return (su2){1.0, 0.0, 0.0, 0.0}; }

static inline su2 su2_add(su2 A, su2 B)
{
    return (su2){A.a0 + B.a0, A.a1 + B.a1, A.a2 + B.a2, A.a3 + B.a3};
}

static inline su2 su2_scale(su2 A, double s)
{
    return (su2){s * A.a0, s * A.a1, s * A.a2, s * A.a3};
}

/* Matrix product A*B (16 multiply-adds instead of 2x2 complex arithmetic). */
static inline su2 su2_mul(su2 A, su2 B)
{
    su2 C;
    C.a0 = A.a0 * B.a0 - (A.a1 * B.a1 + A.a2 * B.a2 + A.a3 * B.a3);
    C.a1 = A.a0 * B.a1 + B.a0 * A.a1 - (A.a2 * B.a3 - A.a3 * B.a2);
    C.a2 = A.a0 * B.a2 + B.a0 * A.a2 - (A.a3 * B.a1 - A.a1 * B.a3);
    C.a3 = A.a0 * B.a3 + B.a0 * A.a3 - (A.a1 * B.a2 - A.a2 * B.a1);
    return C;
}

/* Hermitian conjugate (= inverse for SU(2)). */
static inline su2 su2_adj(su2 A) { return (su2){A.a0, -A.a1, -A.a2, -A.a3}; }

/* Determinant: 1 for SU(2), k^2 for a sum of SU(2) matrices. */
static inline double su2_det(su2 A)
{
    return A.a0 * A.a0 + A.a1 * A.a1 + A.a2 * A.a2 + A.a3 * A.a3;
}

/* Re Tr U = 2 a0. */
static inline double su2_trace(su2 A) { return 2.0 * A.a0; }

/* Project back onto SU(2) (removes round-off drift). */
static inline su2 su2_normalize(su2 A)
{
    double n = sqrt(su2_det(A));
    if (n == 0.0) return su2_identity();
    return su2_scale(A, 1.0 / n);
}

void su2_print(const char *name, su2 A);

#endif /* SU2_H */
