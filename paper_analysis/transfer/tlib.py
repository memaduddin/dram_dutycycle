
"""Shared code for the transferability analysis.

Reads the raw DRAMsim3 outputs in place; writes only to paper_analysis/outputs/transfer/.
"""
import configparser, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
WD = paths.ROOT
REPO = paths.ROOT
S2 = paths.EXTENDED
OUT = paths.OUT_TRANSFER

CONFIGS = {  # configuration file used by each run set
    "DDR4_8Gb_x8_3200.ini": f"{REPO}/data/DDR4_8Gb_x8_3200.ini",
    "DDR4_8Gb_x8_3200_4ch.ini": f"{S2}/configs/DDR4_8Gb_x8_3200_4ch.ini",
    "HBM2_8Gb_x128.ini": f"{S2}/configs/HBM2_8Gb_x128.ini",
}
# run sets: (folder, configuration, traffic, pass label)
SETS = [
    (f"{REPO}/results/runs", "DDR4_8Gb_x8_3200.ini", "unfiltered", "A"),
    (f"{REPO}/gromacs/results/runs", "DDR4_8Gb_x8_3200.ini", "unfiltered", "A"),
    (f"{S2}/runs_spmv_ddr4", "DDR4_8Gb_x8_3200.ini", "unfiltered", "B"),
    (f"{S2}/runs_cf_ddr4", "DDR4_8Gb_x8_3200.ini", "cache-filtered", "B"),
    (f"{S2}/runs_cf_gemm", "DDR4_8Gb_x8_3200.ini", "cache-filtered", "B"),
    (f"{S2}/runs_ddr4_4ch", "DDR4_8Gb_x8_3200_4ch.ini", "unfiltered", "B first pass"),
    (f"{S2}/runs_ddr4_4ch_b", "DDR4_8Gb_x8_3200_4ch.ini", "unfiltered", "B rerun"),
    (f"{S2}/runs_hbm2", "HBM2_8Gb_x128.ini", "unfiltered", "B first pass"),
    (f"{S2}/runs_hbm2_b", "HBM2_8Gb_x128.ini", "unfiltered", "B rerun"),
]
DEVICE = {"DDR4_8Gb_x8_3200.ini": "DDR4-3200, 1 channel", "DDR4_8Gb_x8_3200_4ch.ini": "DDR4-3200, 4 channels",
          "HBM2_8Gb_x128.ini": "HBM2 x128, 8 channels"}
LONG = {"w5_ff1_1M", "g2_nb50_1M"}

def family_pattern(win, traffic):
    if win.startswith("w"):
        fam, pat = "GEMM-AI", ("GEMM-AI 48%" if win.startswith("w5_ff1") else "GEMM-AI 85%")
    elif win.startswith("g"):
        kind = {"nb": "nonbonded", "sp": "spread", "ff": "fft", "ga": "gather"}[win.split("_")[1][:2]]
        fam, pat = "GROMACS", f"GROMACS {kind}"
    elif win.startswith("sp_") or win.startswith("cf_sten") or win.startswith("cf_rand"):
        fam = "SpMV"; pat = "SpMV stencil" if "sten" in win else "SpMV irregular"
    elif win.startswith("cf_"):
        fam = "GEMM-AI"; pat = {"cf_attn": "GEMM-AI attention", "cf_ff1": "GEMM-AI feed-forward 1",
                                "cf_ff2": "GEMM-AI feed-forward 2"}[win if win == "cf_attn" else win[:6]]
    else:
        raise ValueError(win)
    return fam, pat

def config_params(name):
    cp = configparser.ConfigParser(inline_comment_prefixes=(";", "#")); cp.read(CONFIGS[name])
    g = lambda s, k: cp.get(s, k)
    return {"channels": int(g("system", "channels")), "BL": int(g("dram_structure", "BL")),
            "tCK": float(g("timing", "tCK"))}   # ranks are read from each run's own output

def _sum(v):
    return sum(float(x) for x in v.values()) if isinstance(v, dict) else float(v)

def load_run(d, cfg):
    j = json.load(open(f"{d}/dramsim3.json")); meta = json.load(open(f"{d}/meta.json"))
    acc = {}; T = None; ranks_seen = 0; ia_vals = []; ia_cnt = []
    keys = {"read_cmds": "num_read_cmds", "write_cmds": "num_write_cmds", "reads_done": "num_reads_done",
            "writes_done": "num_writes_done", "acts": "num_act_cmds", "pres": "num_pre_cmds",
            "ondemand_pres": "num_ondemand_pres", "read_row_hits": "num_read_row_hits",
            "write_row_hits": "num_write_row_hits", "write_buf_hits": "num_write_buf_hits",
            "ref_cmds": "num_ref_cmds", "refb_cmds": "num_refb_cmds", "srefe_cmds": "num_srefe_cmds",
            "rank_active_cycles": "rank_active_cycles", "sref_cycles": "sref_cycles",
            "all_bank_idle_cycles": "all_bank_idle_cycles",
            "E_act_stb": "act_stb_energy", "E_pre_stb": "pre_stb_energy", "E_sref": "sref_energy",
            "E_ref": "ref_energy", "E_refb": "refb_energy", "E_read": "read_energy", "E_write": "write_energy",
            "E_act": "act_energy", "E_total": "total_energy"}
    for ch, c in sorted(j.items(), key=lambda kv: int(kv[0])):
        for k, src in keys.items():
            acc[k] = acc.get(k, 0.0) + _sum(c[src])
        t = int(c["num_cycles"]); assert T is None or T == t; T = t
        ranks_seen += len(c["rank_active_cycles"]) if isinstance(c["rank_active_cycles"], dict) else 1
        for v, n in (c.get("interarrival_latency") or {}).items():
            try: ia_vals.append(float(v)); ia_cnt.append(float(n))
            except ValueError: pass
    parts = ["E_act_stb", "E_pre_stb", "E_sref", "E_ref", "E_refb", "E_read", "E_write", "E_act"]
    assert abs(sum(acc[p] for p in parts) - acc["E_total"]) <= 1e-9 * acc["E_total"]
    r = {k: (int(v) if not k.startswith("E_") else v) for k, v in acc.items()}
    r.update({"T": T, "ranks_total": ranks_seen, "stride": float(meta["stride"]), "records": int(meta["records"]),
              "returncode": int(meta.get("returncode", 0))})
    if ia_cnt:
        v, n = np.array(ia_vals), np.array(ia_cnt); m = (v * n).sum() / n.sum()
        r["interarrival_mean"] = m; r["interarrival_cv"] = np.sqrt(((v - m) ** 2 * n).sum() / n.sum()) / m
    return r

def load_all():
    rows = []
    for root, cfgname, traffic, pas in SETS:
        cfg = config_params(cfgname)
        for d in sorted(glob.glob(f"{root}/*/*/s*")):
            if not os.path.exists(f"{d}/dramsim3.json"):
                continue
            win, arr = d.split("/")[-3:-1]
            fam, pat = family_pattern(win, traffic)
            rows.append({"family": fam, "pattern": pat, "window": win, "arrival": arr, "traffic": traffic,
                         "config": cfgname, "device": DEVICE[cfgname], "pass": pas, "long_window": win in LONG,
                         "channels": cfg["channels"], "burst_cycles": cfg["BL"] // 2, "tCK_ns": cfg["tCK"],
                         "run_dir": os.path.relpath(d, WD), **load_run(d, cfg)})
    df = pd.DataFrame(rows)
    df["Nreq"] = df.reads_done + df.writes_done          # completed logical requests
    df["Ncmd"] = df.read_cmds + df.write_cmds            # physical data-transfer commands
    df["E"] = df.E_total
    df["c"] = df["T"] / df.Ncmd                          # cycles per physical command
    df["e"] = df.E / df.Ncmd                             # energy per physical command
    df["cycles_per_req"] = df["T"] / df.Nreq
    df["offered_occupancy"] = df.burst_cycles / (df.stride * df.channels)   # nominal, per channel, if spread evenly
    df["bus_occupancy"] = df.burst_cycles * df.Ncmd / (df["T"] * df.channels)  # actual data-bus occupancy
    df["saturated"] = df.cycles_per_req > 1.02 * df.stride
    df["complete"] = (df.Nreq == df.records) & (df.returncode == 0)
    rc = df.ranks_total * df["T"]
    df["res_active"] = df.rank_active_cycles / rc
    df["res_sref"] = df.sref_cycles / rc
    df["res_precharged"] = 1 - df.res_active - df.res_sref
    df["acts_per_cmd"] = df.acts / df.Ncmd
    df["write_frac_cmd"] = df.write_cmds / df.Ncmd
    df["cmd_per_req"] = df.Ncmd / df.Nreq
    df["write_buf_hits_per_req"] = df.write_buf_hits / df.Nreq
    df["row_hit_rate"] = (df.read_row_hits + df.write_row_hits) / df.Ncmd
    df["ondemand_pre_frac"] = df.ondemand_pres / df.pres.where(df.pres > 0)
    df["refresh_per_kcycle"] = 1000 * (df.ref_cmds + df.refb_cmds) / df["T"]
    df["E_time_part"] = df.E_act_stb + df.E_pre_stb + df.E_sref + df.E_ref + df.E_refb   # background and refresh
    df["E_cmd_part"] = df.E_read + df.E_write + df.E_act
    return df

# ---------------- fitting and error helpers ----------------
def relfit(c, e):
    """The paper's fit: e = a + b c by least squares weighted by 1/e (relative error). Returns a, b."""
    c = np.asarray(c, float); e = np.asarray(e, float)
    b, a = np.polyfit(c, e, 1, w=1 / e); return a, b

def relfit_pooled(c, e, wts):
    """Pooled fit with extra per-point weights (each window's points sum to the same weight)."""
    c = np.asarray(c, float); e = np.asarray(e, float); w = np.sqrt(np.asarray(wts, float)) / e
    A = np.c_[np.ones_like(c), c] * w[:, None]; sol, *_ = np.linalg.lstsq(A, e * w, rcond=None)
    return sol[0], sol[1]

def pred_e(a, b, c):
    return a + b * np.asarray(c, float)

def ape(a, b, df):
    """Signed and absolute percent error of predicted total energy E = a N + b T (observed N and T)."""
    p = a * df.Ncmd + b * df["T"]
    s = 100 * (p - df.E) / df.E
    return s

def summarize(signed):
    s = np.asarray(signed, float); a = np.abs(s)
    return {"n": len(s), "mape": a.mean(), "median_ape": np.median(a), "max_ape": a.max(), "bias": s.mean(),
            "within_1pct": 100 * (a <= 1).mean(), "within_3pct": 100 * (a <= 3).mean(), "within_5pct": 100 * (a <= 5).mean()}

TRAIN, HOLD, EXTRA = [100, 50, 25, 12, 6], [10, 9, 8, 7], [200, 5]
STRIDES = [200, 100, 50, 25, 12, 10, 9, 8, 7, 6, 5]
P_IDLE = {"self-refresh": 576.0, "precharge power-down": 650.6, "precharge standby": 881.0, "active standby": 1169.0}
B_BOUNDS = {"DDR4_8Gb_x8_3200.ini": (881.0, 1169.0), "DDR4_8Gb_x8_3200_4ch.ini": (3524.0, 4676.0),
            "HBM2_8Gb_x128.ini": (508.8, 652.8)}
