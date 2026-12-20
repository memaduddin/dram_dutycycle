/* cache_filter.c -- passes a pinatrace-style record stream ("<ip>: R|W <addr> <size>")
 * through one set-associative, write-back, write-allocate cache with least-recently-used
 * replacement and 64-byte lines, and writes the memory traffic it generates, in the same
 * record format, 64 bytes per record:
 *   a miss (read or write)            -> "0x0: R <line address> 64"  (fill)
 *   eviction of a dirty line          -> "0x0: W <line address> 64"  (write-back), issued before the fill
 * An access that spans two lines is charged to the line of its first byte.
 * Usage: cache_filter <capacity_bytes> <ways> < records > traffic
 * Statistics go to stderr as one JSON line.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: cache_filter capacity ways\n"); return 2; }
    uint64_t cap = strtoull(argv[1], 0, 10); int ways = atoi(argv[2]);
    uint64_t sets = cap / 64 / ways;
    if (sets == 0 || (sets & (sets - 1))) { fprintf(stderr, "sets must be a power of two\n"); return 2; }
    uint64_t *tag = calloc(sets * ways, sizeof *tag), *stamp = calloc(sets * ways, sizeof *stamp);
    unsigned char *valid = calloc(sets * ways, 1), *dirty = calloc(sets * ways, 1);
    static char buf[1 << 20]; setvbuf(stdin, buf, _IOFBF, sizeof buf);
    static char obuf[1 << 20]; setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
    char line[256]; uint64_t now = 0, acc = 0, rd = 0, wr = 0, miss = 0, wb = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == '#') { fputs(line, stdout); continue; }   /* markers pass through */
        char *p = strchr(line, ':'); if (!p) continue;
        p++; while (*p == ' ') p++;
        char op = *p; if (op != 'R' && op != 'W') continue;
        uint64_t addr = strtoull(p + 2, 0, 16), ln = addr >> 6, set = ln & (sets - 1);
        acc++; if (op == 'R') rd++; else wr++; now++;
        uint64_t *t = tag + set * ways, *s = stamp + set * ways; unsigned char *v = valid + set * ways, *d = dirty + set * ways;
        int hit = -1;
        for (int w = 0; w < ways; w++) if (v[w] && t[w] == ln) { hit = w; break; }
        if (hit < 0) {
            int vic = 0;
            for (int w = 0; w < ways; w++) { if (!v[w]) { vic = w; break; } if (s[w] < s[vic]) vic = w; }
            if (v[vic] && d[vic]) { printf("0x0: W 0x%lx 64\n", t[vic] << 6); wb++; }
            printf("0x0: R 0x%lx 64\n", ln << 6); miss++;
            t[vic] = ln; v[vic] = 1; d[vic] = 0; hit = vic;
        }
        s[hit] = now; if (op == 'W') d[hit] = 1;
    }
    fprintf(stderr, "{\"capacity\": %lu, \"ways\": %d, \"accesses\": %lu, \"reads\": %lu, \"writes\": %lu, "
            "\"misses\": %lu, \"writebacks\": %lu, \"miss_rate\": %.6f}\n", cap, ways, acc, rd, wr, miss, wb,
            acc ? (double)miss / acc : 0.0);
    return 0;
}
