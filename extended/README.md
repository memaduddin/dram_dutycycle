# Cache-filtered, four-channel DDR4 and HBM2 run sets

These sets support the transfer study (Section VI) and the selection study on further configurations
(Section VII-B, Table IX). Their SpMV instance is the 64^3 one, with 27 nonzeros in every random row, not the 48^3
instance of the main configuration.

**Device files** (`configs/`; see `NOTICE`)
- `DDR4_8Gb_x8_3200_4ch.ini`: four cache-line-interleaved DDR4-3200 channels.
- `HBM2_8Gb_x128.ini`: DRAMsim3's 8 Gb HBM2 device with eight 128-bit channels, unmodified.

**Trace windows** (`windows/`, 100,000 records each)
- `sp_{sten,rand}{25,50,75}`: SpMV on 64^3 matrices of 262,144 rows. The stencil has 6,859,000 nonzeros; the random
  matrix has the diagonal plus 26 uniformly random columns per row (7,077,888). Made with `workload/spmv.c` and
  `tracing/trace_spmv.sh` (`trace_spmv.sh stencil sp_sten 64`).
- `cf_*`: traffic after `tracing/cache_filter.c`, one 2 MB, 16-way, write-back, write-allocate cache with
  least-recently-used replacement and 64-byte lines. Misses become 64-byte reads and dirty evictions become 64-byte
  writes; the filter's counts are in `cachefilter/*_stats.json`.
  - `cf_sten*` and `cf_rand*`: the 64^3 SpMV traffic.
  - `cf_attn`: one window spanning the four attention projections of GEMM-AI, whose 1 MB weights stay resident.
  - `cf_ff1_*` and `cf_ff2_*`: three windows per feed-forward multiplication.
- The four-channel and HBM2 sets also use the GEMM-AI windows in `data/windows/`.

**Raw outputs** (`runs_*/<window>/uniform/s<stride>/`, evenly spaced arrivals)

| Set | Device | Windows | Strides (memory cycles per request) |
|---|---|---|---|
| `runs_spmv_ddr4` | DDR4, 1 channel | 6 SpMV 64^3 | 200 to 5 (eleven) |
| `runs_cf_ddr4` | DDR4, 1 channel | 6 cache-filtered SpMV | 200 to 5 |
| `runs_cf_gemm` | DDR4, 1 channel | 7 cache-filtered GEMM-AI | 200 to 5 |
| `runs_ddr4_4ch` | DDR4, 4 channels | 6 GEMM-AI, 3 SpMV stencil | 50 to 1.25 (first pass) |
| `runs_ddr4_4ch_b` | DDR4, 4 channels | 6 GEMM-AI | 50 to 3 (rerun below saturation) |
| `runs_hbm2` | HBM2, 8 channels | 6 GEMM-AI, 3 SpMV stencil | 12.5 to 0.3125 (first pass) |
| `runs_hbm2_b` | HBM2, 8 channels | 6 GEMM-AI, 3 SpMV stencil | 25 to 1.4 (rerun below saturation) |

**Saturation.** On multi-channel devices one trace window loads one channel most heavily, so the first pass
included saturated strides. The rerun covers strides below saturation. The analyses keep unsaturated points and
prefer the rerun where a window and stride appear in both passes (`paper_analysis/transfer/s3_coefficients.py`).

**To rerun a set**, build the patched simulator (`make simulator`), then for example:

    python3 sweep/run_sweep2.py --windows-dir extended/windows --windows sp_sten25,sp_sten50,sp_sten75 \
        --config extended/configs/HBM2_8Gb_x128.ini --strides 25,12.5,8,6.25,5,4,3.125,2.5,2.25,2,1.6,1.4 \
        --out extended/runs_hbm2_b
