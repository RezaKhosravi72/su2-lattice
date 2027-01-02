#include <stdio.h>
#include "su2.h"

void su2_print(const char *name, su2 A)
{
    printf("%s = (% .6f, % .6f, % .6f, % .6f)  det = %.12f\n",
           name, A.a0, A.a1, A.a2, A.a3, su2_det(A));
}
