/* spmv.c -- compressed sparse row (CSR) sparse matrix-vector multiplication,
 * y = A x, for the fixed-work sweep. Plain C so that every access reaches the
 * trace; build with gcc -O1 -fno-tree-vectorize, as for gemm_transformer.c.
 *
 * Usage: spmv <stencil|random> [grid_edge=64] [calls=1]
 *   stencil  HPCG-style 27-point stencil on an edge^3 grid: diagonal 26,
 *            every in-grid neighbour -1 (structured, indirect access).
 *   random   the same number of rows, 27 nonzeros per row: the diagonal plus
 *            26 distinct columns drawn uniformly at random (fixed seed),
 *            sorted within the row (irregular, data-dependent access).
 * Matrix generation runs before the first call of spmv(), the only kernel.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

__attribute__((noinline))
void spmv(int n, const int *restrict rowptr, const int *restrict col,
          const double *restrict val, const double *restrict x, double *restrict y) {
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = rowptr[i]; j < rowptr[i + 1]; j++)
            s += val[j] * x[col[j]];
        y[i] = s;
    }
}

static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: spmv <stencil|random> [edge] [calls]\n"); return 2; }
    int stencil = strcmp(argv[1], "stencil") == 0;
    if (!stencil && strcmp(argv[1], "random") != 0) { fprintf(stderr, "unknown mode %s\n", argv[1]); return 2; }
    int e = argc > 2 ? atoi(argv[2]) : 64, calls = argc > 3 ? atoi(argv[3]) : 1;
    int n = e * e * e;
    long cap = 27L * n;
    int *rowptr = malloc((size_t)(n + 1) * sizeof *rowptr);
    int *col = malloc((size_t)cap * sizeof *col);
    double *val = malloc((size_t)cap * sizeof *val);
    double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
    long k = 0;
    rowptr[0] = 0;
    for (int i = 0; i < n; i++) {
        if (stencil) {
            int iz = i / (e * e), iy = (i / e) % e, ix = i % e;
            for (int dz = -1; dz <= 1; dz++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int z = iz + dz, yy = iy + dy, xx = ix + dx;
                        if (z < 0 || z >= e || yy < 0 || yy >= e || xx < 0 || xx >= e) continue;
                        int c = (z * e + yy) * e + xx;
                        col[k] = c; val[k] = (c == i) ? 26.0 : -1.0; k++;
                    }
        } else {
            int row[27]; int m = 0;
            row[m++] = i;
            while (m < 27) {
                int c = (int)(next() % (uint64_t)n), dup = 0;
                for (int t = 0; t < m; t++) if (row[t] == c) { dup = 1; break; }
                if (!dup) row[m++] = c;
            }
            for (int a = 1; a < 27; a++) {          /* insertion sort */
                int v = row[a], b = a - 1;
                while (b >= 0 && row[b] > v) { row[b + 1] = row[b]; b--; }
                row[b + 1] = v;
            }
            for (int t = 0; t < 27; t++) { col[k] = row[t]; val[k] = (row[t] == i) ? 26.0 : -1.0; k++; }
        }
        rowptr[i + 1] = (int)k;
    }
    for (int i = 0; i < n; i++) x[i] = 1.0 + 0.1 * (i % 7);
    for (int c = 0; c < calls; c++) spmv(n, rowptr, col, val, x, y);
    double s = 0.0;
    for (int i = 0; i < n; i++) s += y[i];
    printf("mode %s edge %d rows %d nonzeros %ld calls %d checksum %.6f\n", argv[1], e, n, k, calls, s);
    return 0;
}
