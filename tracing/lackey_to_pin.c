/* lackey_to_pin.c -- valgrind lackey --trace-mem output to pinatrace-style records,
 * keeping only accesses issued by instructions in [lo, hi), with the same rules as
 * lackey_filter.c (a modify becomes a read followed by a write).
 * Usage: lackey_to_pin <lo hex> <hi hex> < lackey_log > records
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    uint64_t lo = strtoull(argv[1], 0, 16), hi = strtoull(argv[2], 0, 16), ip = 0;
    static char buf[1 << 20]; setvbuf(stdin, buf, _IOFBF, sizeof buf);
    static char obuf[1 << 20]; setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
    char line[256]; int calls = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == 'I') { ip = strtoull(line + 3, 0, 16); if (ip == lo) printf("# call %d\n", ++calls); continue; }
        if (line[0] != ' ' || (line[1] != 'L' && line[1] != 'S' && line[1] != 'M')) continue;
        if (ip < lo || ip >= hi) continue;
        char *comma; uint64_t addr = strtoull(line + 3, &comma, 16); int size = atoi(comma + 1);
        if (line[1] == 'L' || line[1] == 'M') printf("0x%lx: R 0x%lx %d\n", ip, addr, size);
        if (line[1] == 'S' || line[1] == 'M') printf("0x%lx: W 0x%lx %d\n", ip, addr, size);
    }
    return 0;
}
