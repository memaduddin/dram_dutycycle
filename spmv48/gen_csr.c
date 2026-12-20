/* gen_csr.c -- builds the two SpMV matrices natively and writes them as binary CSR:
 * int n, long nnz, int rowptr[n+1], int col[nnz], double val[nnz].
 *   stencil  27-point stencil on an edge^3 grid (HPCG operator): diagonal 26, neighbours -1
 *   random   the same row lengths as the stencil; the diagonal plus distinct uniformly random
 *            columns (xorshift64, fixed seed), sorted within the row
 * Usage: gen_csr <stencil|random> <edge> <out.bin> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage\n"); return 2; }
    int stencil = strcmp(argv[1], "stencil") == 0, e = atoi(argv[2]), n = e * e * e;
    int *rowptr = malloc((size_t)(n + 1) * sizeof *rowptr);
    int *col = malloc(27L * n * sizeof *col); double *val = malloc(27L * n * sizeof *val);
    long k = 0; rowptr[0] = 0;
    for (int i = 0; i < n; i++) {
        int iz = i / (e * e), iy = (i / e) % e, ix = i % e, len = 0, row[27];
        for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            int z = iz + dz, yy = iy + dy, xx = ix + dx;
            if (z < 0 || z >= e || yy < 0 || yy >= e || xx < 0 || xx >= e) continue;
            row[len++] = (z * e + yy) * e + xx;
        }
        if (!stencil) {
            int m = 0; row[m++] = i;
            while (m < len) {
                int c = (int)(next() % (uint64_t)n), dup = 0;
                for (int t = 0; t < m; t++) if (row[t] == c) { dup = 1; break; }
                if (!dup) row[m++] = c;
            }
            for (int a = 1; a < len; a++) { int v = row[a], b = a - 1; while (b >= 0 && row[b] > v) { row[b + 1] = row[b]; b--; } row[b + 1] = v; }
        }
        for (int t = 0; t < len; t++) { col[k] = row[t]; val[k] = (row[t] == i) ? 26.0 : -1.0; k++; }
        rowptr[i + 1] = (int)k;
    }
    FILE *f = fopen(argv[3], "wb");
    fwrite(&n, sizeof n, 1, f); fwrite(&k, sizeof k, 1, f);
    fwrite(rowptr, sizeof *rowptr, n + 1, f); fwrite(col, sizeof *col, k, f); fwrite(val, sizeof *val, k, f); fclose(f);
    printf("mode %s edge %d rows %d nonzeros %ld\n", argv[1], e, n, k);
    return 0;
}
