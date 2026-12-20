/* spmv_load.c -- loads a CSR matrix written by gen_csr and runs one y = A x, so that the
 * trace records the kernel and the loading, not matrix construction. The matrix is passed
 * as a structure without restrict, so the compiler reloads its fields after each store to y.
 * Build: gcc -O1 -fno-tree-vectorize. Usage: spmv_load <matrix.bin> */
#include <stdio.h>
#include <stdlib.h>
typedef struct { int n; int *rowptr; int *col; double *val; } csr_t;
__attribute__((noinline))
void spmv(const csr_t *A, const double *x, double *y) {
    for (int i = 0; i < A->n; i++) {
        double s = 0.0;
        for (int j = A->rowptr[i]; j < A->rowptr[i + 1]; j++) s += A->val[j] * x[A->col[j]];
        y[i] = s;
    }
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); csr_t A; long nnz;
    if (!f || fread(&A.n, sizeof A.n, 1, f) != 1 || fread(&nnz, sizeof nnz, 1, f) != 1) return 2;
    A.rowptr = malloc((size_t)(A.n + 1) * sizeof *A.rowptr);
    A.col = malloc((size_t)nnz * sizeof *A.col); A.val = malloc((size_t)nnz * sizeof *A.val);
    double *x = malloc((size_t)A.n * sizeof *x), *y = malloc((size_t)A.n * sizeof *y);
    if (fread(A.rowptr, sizeof *A.rowptr, A.n + 1, f) != (size_t)(A.n + 1) || fread(A.col, sizeof *A.col, nnz, f) != (size_t)nnz ||
        fread(A.val, sizeof *A.val, nnz, f) != (size_t)nnz) return 3;
    fclose(f);
    for (int i = 0; i < A.n; i++) x[i] = 1.0 + 0.1 * (i % 7);
    spmv(&A, x, y);
    double s = 0.0; for (int i = 0; i < A.n; i++) s += y[i];
    printf("rows %d nonzeros %ld checksum %.6f\n", A.n, nnz, s);
    return 0;
}
