r"""
analyze_matched_coverage.py - coverage of the error bounds on a common population of gaps.

Companion to analyze_v3.py: it uses the same participant splits and the same pooled and participant-balanced calibration
(whole-trip configuration only, without the covariance baselines) and adds
  - coverage on the natural gaps that have a matched artificial gap,
  - coverage on the artificial gaps with each natural gap weighted once,
  - coverage of the duration-specific quantile on natural and artificial gaps,
  - coverage after the quantile is calibrated on natural gaps, on the matched natural gaps.

Run in the folder holding outage_trips_v3b.csv, outage_windows_v3b.csv, outage_gaps_v3b.csv:
    python analyze_matched_coverage.py
Writes v3b_bounds_splits_matched.csv (one row per split) and v3b_matched_coverage_summary.txt. No coordinates.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--suffix", default="_v3b")
ap.add_argument("--splits", type=int, default=100)
ap.add_argument("--cap", type=int, default=20000, help="windows per participant used for the bounds (0 = all)")
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
P = lambda n: os.path.join(a.dir, n + a.suffix + ".csv")
PRE = a.suffix.strip("_") + "_"
O = lambda n: os.path.join(a.dir, n.replace("v3_", PRE, 1))
LOG = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.append(s)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
STR = {"driver": str, "device": str, "date": str, "trip": str}
ALPHA = 0.1
rng = np.random.default_rng(a.seed)

T = pd.read_csv(P("outage_trips"), dtype=STR)
say("reading windows ...")
W = pd.read_csv(P("outage_windows"), dtype=STR)
G = pd.read_csv(P("outage_gaps"), dtype=STR)
for d in (W, G):
    d.rename(columns={"err_gyro+obd": "err_trip", "duration_s": "D"}, inplace=True)
    for c in ("accel_fit_r2", "causal_r2", "hist_r2_med", "hist_corr_med", "causal_corr", "pre_corr", "pre_corr_causal", "pre_corr_hist",
              "hd_fit_resid_deg", "hd_resid_causal", "hd_resid_hist", "err_causal", "err_hist", "hist_gate_rate"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["tier"] = np.where(d.obd_interval_s <= 2, "fast", np.where(d.obd_interval_s <= 5, "mid", "slow"))
CFG = ["trip", "causal", "hist"]
NAME = dict(trip="whole trip", causal="before outage", hist="earlier trips")

# ---------------- 1. cohort ----------------
ok = T[T.status == "ok"]
say("\n[1] cohort")
say("    trips tried %d | status %s" % (len(T), T.status.str.slice(0, 30).value_counts().to_dict()))
say("    participants with windows %d | devices %d | participants with more than one device %d"
    % (W.driver.nunique(), W.groupby("driver").device.nunique().sum(), (W.groupby("driver").device.nunique() > 1).sum()))
say("    windows %d | real gaps %d (%d participants) | artificial gaps %d (real gaps with at least one match: %d)"
    % (len(W), (G.kind == "real").sum(), G[G.kind == "real"].driver.nunique(), (G.kind == "placebo").sum(),
       G[G.kind == "placebo"].groupby(["driver", "date", "trip", "gap_id"]).ngroups))
say("    participants per OBD tier:", W.groupby("tier").driver.nunique().to_dict())
say("    trips with device history: %d of %d ; history disagrees on gyro sign: %d ; mounting moved > 10 deg: %d"
    % ((ok.hist_n >= 2).sum(), len(ok), (ok.hist_sign_agree == 0).sum(), (ok.hist_tilt_diff_deg > 10).sum()))
G = G[G.imu_gap_in_gap_s <= 2].copy()

# ---------------- 2. calibration configurations ----------------
say("\n[2] real-time method under the three calibrations (same outages; median / p90 in m)")
def cfg_table(df, label):
    cc = df.dropna(subset=["err_trip", "err_causal", "err_hist"])
    say("    %-18s n=%8d (all three available: %d)" % (label, len(df), len(cc)))
    for c in CFG:
        say("        %-14s all: %7.1f / %7.1f    complete cases: %7.1f / %7.1f" % (NAME[c], df["err_" + c].median(), df["err_" + c].quantile(.9),
            cc["err_" + c].median() if len(cc) else np.nan, cc["err_" + c].quantile(.9) if len(cc) else np.nan))
    if len(cc):
        say("        paired median ratio to whole-trip: before outage %.3f, earlier trips %.3f"
            % (np.median((cc.err_causal + 1) / (cc.err_trip + 1)), np.median((cc.err_hist + 1) / (cc.err_trip + 1))))
for D in sorted(W.D.unique()):
    cfg_table(W[W.D == D], "masked %d s" % D)
cfg_table(G[G.kind == "real"], "real gaps")
cfg_table(G[G.kind == "placebo"], "artificial gaps")
x = W[(W.D == 60) & W.err_hist.notna()]
if len(x):
    say("    earlier-trips calibration at 60 s by state of the history:")
    for nm, m in (("mounting within 10 deg, sign agrees", (x.hist_tilt_diff_deg <= 10) & (x.hist_sign_agree == 1)),
                  ("mounting moved > 10 deg", x.hist_tilt_diff_deg > 10), ("sign disagrees", x.hist_sign_agree == 0)):
        if m.sum():
            say("        %-36s n=%7d  earlier trips %.1f m   whole trip %.1f m" % (nm, m.sum(), x.err_hist[m].median(), x.err_trip[m].median()))

# ---------------- 3. real gaps against matched artificial gaps ----------------
say("\n[3] real gaps against matched artificial gaps (same trip, same gap length, same start rule)")
KEY = ["driver", "date", "trip", "gap_id"]
G["obd_state"] = np.where(G.tier == "slow", "slow device", np.where(G.obd_gap_in_gap_s > 10, "OBD paused", "OBD running"))
real = G[G.kind == "real"].set_index(KEY); plc = G[G.kind == "placebo"]
MR = []
def boot_ci(v, grp, n=2000):
    g = pd.Series(v).groupby(np.asarray(grp)); sm = g.sum().values; ct = g.count().values
    if len(sm) < 3:
        return (np.nan, np.nan)
    ii = rng.integers(0, len(sm), (n, len(sm)))
    return tuple(np.percentile(sm[ii].sum(1) / ct[ii].sum(1), [2.5, 97.5]))
def matched(col, label_prefix=""):
    pm = np.log1p(plc[col]).groupby([plc[k] for k in KEY]).mean().rename("pl")
    j = real.join(pm, how="inner").dropna(subset=[col, "pl"])
    if not len(j):
        say("    no matched pairs for", col); return None
    j = j.assign(lr=np.log1p(j[col]) - j.pl).reset_index()
    def line(name, m):
        m = np.asarray(m)
        if m.sum() < 20:
            return
        v = j.lr.values[m]; lo, hi = boot_ci(v, j.driver.values[m])
        MR.append(dict(error=col, stratum=name, pairs=int(m.sum()), participants=j.driver[m].nunique(), mean_log_ratio=v.mean(),
                       ratio=np.exp(v.mean()), ci_lo=np.exp(lo), ci_hi=np.exp(hi), share_real_worse=(v > 0).mean(),
                       median_real_m=j[col][m].median(), median_artificial_m=np.expm1(j.pl[m]).median()))
        say("    %-40s pairs %6d  real/artificial error ratio %.2f  (95%% CI %.2f-%.2f, participants resampled)  real worse in %.0f%%  medians %.1f vs %.1f m"
            % (label_prefix + name, m.sum(), np.exp(v.mean()), np.exp(lo), np.exp(hi), 100 * (v > 0).mean(), j[col][m].median(), np.expm1(j.pl[m]).median()))
    line("all", np.ones(len(j), bool))
    return j, line
r = matched("err_trip")
if r:
    j, line = r
    for s_ in ("OBD running", "OBD paused", "slow device"):
        line("  " + s_ + " (in the real gap)", j.obd_state == s_)
    for lo, hi in ((10, 12), (12, 29), (29, 39), (39, 180)):
        line("  gap %d-%d s" % (lo, hi), (j.gap_s > lo) & (j.gap_s <= hi))
    line("  satellites before gap <= 5", j.nsat_before <= 5); line("  satellites before gap >= 8", j.nsat_before >= 8)
    line("  gap in first 3 min of trip", j.start_s < 180); line("  gap after first 3 min", j.start_s >= 180)
    line("  gap in last 2 min of trip", j.t_to_end_s < 120)
    line("  gate passed", j.gate_pass == 1); line("  gate failed", j.gate_pass == 0)
    for c in ("err_causal", "err_hist", "err_hold"):
        matched(c, c.replace("err_", "") + ": ")
    say("    conditions before the gap, real vs artificial (medians unless stated):")
    for c, f in (("nsat_before", "median"), ("nsat_min30", "median"), ("pre_fix_n30", "median"), ("pre_speed_resid_kmh", "median"),
                 ("pre_pos_incons_m", "median"), ("start_speed_kmh", "median"), ("abs_turn_deg", "median"), ("stop_frac", "mean"), ("dr_dist_m", "median")):
        say("        %-22s real %8.2f   artificial %8.2f" % (c, getattr(G[G.kind == "real"][c], f)(), getattr(plc[c], f)()))
    ns = G[G.tier != "slow"]
    say("        OBD paused > 10 s (non-slow devices): real %.1f%%   artificial %.1f%%"
        % (100 * (ns[ns.kind == "real"].obd_gap_in_gap_s > 10).mean(), 100 * (ns[ns.kind == "placebo"].obd_gap_in_gap_s > 10).mean()))
# (the matched-comparison table is written by analyze_v3.py)

# ---------------- 4. bounds ----------------
if a.cap:
    keep = np.concatenate([rng.permutation(ix)[:a.cap] for ix in W.groupby("driver").indices.values()])
    Wb = W.iloc[np.sort(keep)].reset_index(drop=True)
else:
    Wb = W.reset_index(drop=True)
Gr = G[G.kind == "real"].reset_index(drop=True); Gp = G[G.kind == "placebo"].reset_index(drop=True)
DUR = np.array(sorted(Wb.D.unique()))
HEALTH = dict(trip=("gyro_gps_corr", "accel_fit_r2"), causal=("causal_corr", "causal_r2"), hist=("hist_corr_med", "hist_r2_med"))
HD = dict(trip="hd_fit_resid_deg", causal="hd_resid_causal", hist="hd_resid_hist")
PC = dict(trip="pre_corr", causal="pre_corr_causal", hist="pre_corr_hist")
GROUPS = dict(duration=[0], motion=[1, 2, 3], obd=[4], health=[5, 6, 7], heading=[8, 9, 10, 11], sats=[12])
def feats(d, cfg):
    hc, hr = HEALTH[cfg]
    return np.c_[np.log(d.D.clip(lower=1)), np.log1p(d.dr_dist_m.fillna(0)), np.log1p(d.abs_turn_deg.fillna(0)), d.stop_frac.fillna(0),
                 np.log(d.obd_max_dt_s.clip(1, 120)), d[hc].fillna(.5), d[hr].fillna(0).clip(0, 1), d[hr].isna() * 1.,
                 np.log1p(d[HD[cfg]].fillna(1)), d[HD[cfg]].isna() * 1., d[PC[cfg]].fillna(.7), d[PC[cfg]].isna() * 1.,
                 d.nsat_start.clip(0, 12), np.ones(len(d))].astype(float)
def cq(s, alpha=ALPHA):
    s = np.asarray(s); return np.quantile(s, min(1.0, np.ceil((1 - alpha) * (len(s) + 1)) / len(s))) if len(s) else np.inf
def hq(s, grp, alpha=ALPHA):
    """Participant-balanced (hierarchical) conformal quantile: each calibration participant carries weight 1/(K+1),
    shared equally among that participant's outages; the remaining 1/(K+1) sits at +infinity."""
    s = np.asarray(s); grp = np.asarray(grp)
    if not len(s):
        return np.inf
    u, inv, cnt = np.unique(grp, return_inverse=True, return_counts=True); K = len(u)
    w = 1.0 / ((K + 1) * cnt[inv]); o = np.argsort(s); cw = np.cumsum(w[o])
    i = np.searchsorted(cw, 1 - alpha)
    return s[o][i] if i < len(s) else np.inf
def nearest(Dv):
    return DUR[np.abs(np.asarray(Dv)[:, None] - DUR[None, :]).argmin(1)]
try:
    from scipy.optimize import minimize
    from scipy.stats import chi2
    have_sp = False
except Exception:
    have_sp = False; say("    (scipy not found: covariance-propagation baseline skipped)")
JC = ["Jpsi_e", "Jpsi_n", "Jb_e", "Jb_n", "Js_e", "Js_n"]
def Pmat(p, J):
    sp, sps, sb, ss = np.exp(p)
    a_ = sp ** 2 + sps ** 2 * J[:, 0] ** 2 + sb ** 2 * J[:, 2] ** 2 + ss ** 2 * J[:, 4] ** 2
    d_ = sp ** 2 + sps ** 2 * J[:, 1] ** 2 + sb ** 2 * J[:, 3] ** 2 + ss ** 2 * J[:, 5] ** 2
    b_ = sps ** 2 * J[:, 0] * J[:, 1] + sb ** 2 * J[:, 2] * J[:, 3] + ss ** 2 * J[:, 4] * J[:, 5]
    return a_, b_, d_
def cov_fit(J, ex, ey):
    if len(ex) > 150000:
        ii = rng.choice(len(ex), 150000, replace=False); J, ex, ey = J[ii], ex[ii], ey[ii]
    def nll(p):
        a_, b_, d_ = Pmat(p, J); det = np.maximum(a_ * d_ - b_ ** 2, 1e-9)
        return np.mean(np.log(det) + (d_ * ex ** 2 - 2 * b_ * ex * ey + a_ * ey ** 2) / det)
    return minimize(nll, np.log([5.0, 0.03, 0.0005, 0.02]), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-3, fatol=1e-6)).x
def cov_r90(p, J):
    a_, b_, d_ = Pmat(p, J); m = (a_ + d_) / 2; r_ = np.sqrt(((a_ - d_) / 2) ** 2 + b_ ** 2)
    l1, l2 = m + r_, np.maximum(m - r_, 1e-9)
    g_ = (l1 ** 2 + l2 ** 2) / (l1 + l2); h_ = (l1 + l2) ** 2 / (l1 ** 2 + l2 ** 2)
    return np.sqrt(g_ * chi2.ppf(1 - ALPHA, h_))

say("\n[4] bounds at a 90%% target, %d participant splits (40/30/30); windows capped at %d per participant" % (a.splits, a.cap))
drv = np.array(sorted(Wb.driver.unique())); n = len(drv)
splits = [rng.permutation(drv) for _ in range(a.splits)]
ROWS = []; PCV = []; ABL = []
for cfg in ["trip"]:
    ecol = "err_" + cfg
    w_ = Wb[Wb[ecol].notna()].reset_index(drop=True); gr = Gr[Gr[ecol].notna()].reset_index(drop=True); gp = Gp[Gp[ecol].notna()].reset_index(drop=True)
    if len(w_) < 1000:
        say("    %s: too few outages (%d)" % (NAME[cfg], len(w_))); continue
    X, e, y, Dw, wd = feats(w_, cfg), w_[ecol].values, np.log1p(w_[ecol].values), w_.D.values, w_.driver.values
    Xr, er, yr, gdr = feats(gr, cfg), gr[ecol].values, np.log1p(gr[ecol].values), gr.driver.values
    Xp, ep, gdp = feats(gp, cfg), gp[ecol].values, gp.driver.values
    _K = ["driver", "date", "trip", "gap_id"]; _pk = set(map(tuple, gp[_K].drop_duplicates().values))
    mr_ = np.array([t in _pk for t in map(tuple, gr[_K].values)]); wp_ = (1.0 / gp.groupby(_K)[ecol].transform("size")).values
    Dr_, Dp_ = nearest(gr.D.values) if len(gr) else np.array([]), nearest(gp.D.values) if len(gp) else np.array([])
    nonov = (w_.start_s.values % 120) < 30
    if cfg == "trip" and have_sp:
        Jw, Jr = w_[JC].fillna(0).values, gr[JC].fillna(0).values; exw, eyw = w_.err_e.values, w_.err_n.values
    for it, p in enumerate(splits):
        trd, cad, ted = p[:int(.4 * n)], p[int(.4 * n):int(.7 * n)], p[int(.7 * n):]
        tr, ca, te = np.isin(wd, trd), np.isin(wd, cad), np.isin(wd, ted)
        if tr.sum() < 500 or ca.sum() < 100 or te.sum() < 100:
            continue
        b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; pw = X @ b; res = y - pw
        row = dict(config=cfg, split=it, K_cal=len(np.unique(wd[ca])))
        q_pool = cq(res[ca]); q_h = hq(res[ca], wd[ca])
        qd_pool = {D: cq(res[ca & (Dw == D)]) for D in DUR}; qd_h = {D: hq(res[ca & (Dw == D)], wd[ca & (Dw == D)]) for D in DUR}
        def ev(tag, qv):
            bnd = np.expm1(pw[te] + qv); cov = e[te] <= bnd
            row[tag + "_cov_win"] = cov.mean(); row[tag + "_w_win"] = np.median(bnd)
            for D in DUR:
                m = Dw[te] == D; row[tag + "_cov_%d" % D] = cov[m].mean() if m.any() else np.nan
            pcov = pd.Series(cov).groupby(wd[te]).mean()
            row[tag + "_cov_win_participant_mean"] = pcov.mean(); row[tag + "_cov_win_participant_min"] = pcov.min()
            return cov
        ev("pool", q_pool); cov_h = ev("hcp", q_h)
        ev("pool_dur", np.array([qd_pool[D] for D in Dw[te]])); ev("hcp_dur", np.array([qd_h[D] for D in Dw[te]]))
        row["hcp_cov_win_nonoverlap"] = cov_h[nonov[te]].mean() if nonov[te].any() else np.nan
        if cfg == "trip":
            for d_, v in pd.Series(cov_h).groupby(wd[te]).mean().items():
                PCV.append(dict(split=it, driver=d_, cov=v))
        # real and matched artificial gaps of the test participants, bound calibrated on masked windows
        tr_g, tp_g = np.isin(gdr, ted), np.isin(gdp, ted)
        for tag, qv, qd in (("pool", q_pool, qd_pool), ("hcp", q_h, qd_h)):
            if tr_g.sum() >= 10:
                br = np.expm1(Xr[tr_g] @ b + qv); row[tag + "_cov_real"] = (er[tr_g] <= br).mean(); row[tag + "_w_real"] = np.median(br)
                row[tag + "_dur_cov_real"] = (er[tr_g] <= np.expm1(Xr[tr_g] @ b + np.array([qd[D] for D in Dr_[tr_g]]))).mean()
            if tp_g.sum() >= 10:
                bp = np.expm1(Xp[tp_g] @ b + qv); row[tag + "_cov_artificial"] = (ep[tp_g] <= bp).mean(); row[tag + "_w_artificial"] = np.median(bp)
            if tr_g.sum() >= 10 and tp_g.sum() >= 10:
                _cr = er <= np.expm1(Xr @ b + qv); _cp = ep <= np.expm1(Xp @ b + qv)
                _crd = er <= np.expm1(Xr @ b + np.array([qd[D] for D in Dr_])); _cpd = ep <= np.expm1(Xp @ b + np.array([qd[D] for D in Dp_]))
                row[tag + "_cov_real_matched"] = _cr[tr_g & mr_].mean(); row[tag + "_cov_real_unmatched"] = _cr[tr_g & ~mr_].mean() if (tr_g & ~mr_).any() else np.nan
                row[tag + "_cov_artificial_eqw"] = np.average(_cp[tp_g], weights=wp_[tp_g])
                row[tag + "_dur_cov_real_matched"] = _crd[tr_g & mr_].mean(); row[tag + "_dur_cov_artificial_eqw"] = np.average(_cpd[tp_g], weights=wp_[tp_g])
                row[tag + "_dur_w_real"] = np.median(np.expm1(Xr[tr_g] @ b + np.array([qd[D] for D in Dr_[tr_g]])))
                row[tag + "_artificial_minus_real"] = row[tag + "_cov_artificial"] - row[tag + "_cov_real"]
        # quantile taken from real gaps of the calibration participants
        cr_g = np.isin(gdr, cad)
        if cr_g.sum() >= 30 and tr_g.sum() >= 10:
            rg = yr[cr_g] - Xr[cr_g] @ b
            for tag, qv in (("gapcal_pool", cq(rg)), ("gapcal_hcp", hq(rg, gdr[cr_g]))):
                br = np.expm1(Xr[tr_g] @ b + qv); row[tag + "_cov_real"] = (er[tr_g] <= br).mean(); row[tag + "_w_real"] = np.median(br)
                row[tag + "_cov_real_matched"] = (er[tr_g & mr_] <= np.expm1(Xr[tr_g & mr_] @ b + qv)).mean()
        if cfg == "trip":
            # duration-only conformal
            dq = {D: cq(e[ca & (Dw == D)]) for D in DUR}; dw_ = np.array([dq[D] for D in Dw[te]])
            row["dur_only_cov_win"] = (e[te] <= dw_).mean(); row["dur_only_w_win"] = np.median(dw_)
            if tr_g.sum() >= 10:
                row["dur_only_cov_real"] = (er[tr_g] <= np.array([dq[D] for D in Dr_[tr_g]])).mean()
            # covariance propagation (tuned by maximum likelihood), and its conformal correction
            if have_sp:
                m = tr | ca; pc_ = cov_fit(Jw[m], exw[m], eyw[m]); r_te = cov_r90(pc_, Jw[te])
                row["covprop_cov_win"] = (e[te] <= r_te).mean(); row["covprop_w_win"] = np.median(r_te)
                pc2 = cov_fit(Jw[tr], exw[tr], eyw[tr]); sc_ = e / np.maximum(cov_r90(pc2, Jw), 1e-6); qc = cq(sc_[ca])
                row["covprop_conf_cov_win"] = (sc_[te] <= qc).mean(); row["covprop_conf_w_win"] = np.median(qc * cov_r90(pc2, Jw[te]))
                if tr_g.sum() >= 10:
                    row["covprop_cov_real"] = (er[tr_g] <= cov_r90(pc_, Jr[tr_g])).mean()
                    row["covprop_conf_cov_real"] = (er[tr_g] <= qc * cov_r90(pc2, Jr[tr_g])).mean()
            # feature groups
            if it < 30:
                use = []
                for gname in ("duration", "motion", "obd", "health", "heading", "sats"):
                    use += GROUPS[gname]; cols = use + [13]
                    bb = np.linalg.lstsq(X[tr][:, cols], y[tr], rcond=None)[0]; pp = X[:, cols] @ bb; qq = cq((y - pp)[ca]); bd = np.expm1(pp[te] + qq)
                    ABL.append(dict(split=it, features_up_to=gname, cov=(e[te] <= bd).mean(), median_width_m=np.median(bd)))
        ROWS.append(row)
        if it % 20 == 19:
            print("   %s: split %d of %d" % (NAME[cfg], it + 1, a.splits), flush=True)
S = pd.DataFrame(ROWS); S.to_csv(O("v3_bounds_splits_matched.csv"), index=False)
say("\n    coverage on a common population (mean over splits, %):")
for _c in ("pool_cov_win", "pool_cov_artificial_eqw", "pool_cov_real_matched", "pool_cov_real", "pool_cov_artificial", "gapcal_pool_cov_real_matched", "gapcal_pool_cov_real",
           "pool_dur_cov_real", "pool_dur_cov_real_matched", "pool_dur_cov_artificial_eqw", "hcp_cov_win", "hcp_cov_artificial_eqw", "hcp_cov_real_matched", "hcp_cov_real"):
    if _c in S: say("      %-32s %5.1f (sd %.1f)" % (_c, 100 * S[_c].mean(), 100 * S[_c].std()))
for _a, _b in (("pool_cov_artificial_eqw", "pool_cov_real_matched"), ("hcp_cov_artificial_eqw", "hcp_cov_real_matched")):
    _d = 100 * (S[_a] - S[_b]); say("      %s minus %s: %.1f (sd %.1f), positive in %d of %d splits" % (_a, _b, _d.mean(), _d.std(), (_d > 0).sum(), _d.notna().sum()))
with open(O("v3_matched_coverage_summary.txt"), "w", encoding="utf-8") as _f: _f.write("\n".join(LOG))
raise SystemExit(0)
for cfg in CFG:
    s_ = S[S.config == cfg]
    if not len(s_):
        continue
    say("\n    --- calibration: %s (%d splits, %.0f calibration participants on average) ---" % (NAME[cfg], len(s_), s_.K_cal.mean()))
    num = s_.drop(columns=["config", "split", "K_cal"]).replace([np.inf, -np.inf], np.nan)
    say(num.agg(["mean", "std", "min", "max"]).T.dropna(how="all").round(3).to_string())
    for tag in ("pool", "hcp"):
        c = tag + "_artificial_minus_real"
        if c in s_ and s_[c].notna().any():
            d = s_[c].dropna()
            say("    %s: coverage on matched artificial gaps minus coverage on real gaps = %.3f (sd %.3f), positive in %d of %d splits"
                % (tag, d.mean(), d.std(), (d > 0).sum(), len(d)))
    inf_share = np.isinf(s_.hcp_w_win).mean() if "hcp_w_win" in s_ else 0
    if inf_share:
        say("    participant-balanced bound was unbounded in %.0f%% of splits (too few calibration participants for a finite 90%% bound)" % (100 * inf_share))
if PCV:
    pc = pd.DataFrame(PCV).groupby("driver")["cov"].agg(["mean", "size"]).rename(columns={"mean": "coverage", "size": "times_tested"})
    info = W.groupby("driver").agg(trips=("trip", "nunique"), corr_med=("gyro_gps_corr", "median"), r2_med=("accel_fit_r2", "median"),
                                   gate_rate=("gate_pass", "mean"), obd_interval=("obd_interval_s", "median"), err60_med=("err_trip", lambda s: s[W.loc[s.index, "D"] == 60].median()))
    pc = pc.join(info).round(3).sort_values("coverage"); pc.to_csv(O("v3_participant_cov.csv"))
    say("\n    per-participant coverage (whole-trip calibration, participant-balanced bound): %d of %d >= 0.85, %d >= 0.80, minimum %.2f"
        % ((pc.coverage >= .85).sum(), len(pc), (pc.coverage >= .80).sum(), pc.coverage.min()))
    say("    five lowest:\n" + pc.head(5).to_string())
if ABL:
    ab = pd.DataFrame(ABL).groupby("features_up_to", sort=False).agg(coverage=("cov", "mean"), median_width_m=("median_width_m", "mean")).round(3)
    ab.to_csv(O("v3_ablation.csv")); say("\n    feature groups added cumulatively (whole-trip calibration, pooled quantile):\n" + ab.to_string())

# ---------------- 5. gate ----------------
say("\n[5] gate threshold sensitivity (masked 60 s, whole-trip calibration)")
w60 = W[W.D == 60]; GR = []
for c0 in (0.6, 0.7, 0.8, 0.9):
    for r0 in (0.3, 0.5, 0.7):
        m = (w60.gyro_gps_corr >= c0) & (w60.accel_fit_r2 >= r0)
        GR.append(dict(corr_min=c0, r2_min=r0, pass_share=m.mean(), median_pass_m=w60.err_trip[m].median(), median_fail_m=w60.err_trip[~m].median(),
                       p90_pass_m=w60.err_trip[m].quantile(.9), p90_fail_m=w60.err_trip[~m].quantile(.9)))
GRd = pd.DataFrame(GR).round(3); GRd["fail_over_pass"] = (GRd.median_fail_m / GRd.median_pass_m).round(2); GRd.to_csv(O("v3_gate_grid.csv"), index=False)
say(GRd.to_string(index=False))
say("    gate known before the trip starts (share of the device's previous trips that passed), masked 60 s:")
h = w60[w60.hist_gate_rate.notna()]
for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01)):
    m = (h.hist_gate_rate >= lo) & (h.hist_gate_rate < hi)
    if m.sum():
        say("        previous pass rate %.2f-%.2f: %8d windows, %3d participants  median %.1f m  p90 %.1f m"
            % (lo, min(hi, 1), m.sum(), h.driver[m].nunique(), h.err_trip[m].median(), h.err_trip[m].quantile(.9)))
say("    low turning or steady speed as a cause of failing: trips failing the gate by turning per minute (abs_turn of 60 s windows, trip median)")
tt = w60.groupby(["driver", "date", "trip"]).agg(turn=("abs_turn_deg", "median"), gate=("gate_pass", "first"), err=("err_trip", "median"))
for lo, hi in ((0, 15), (15, 40), (40, 90), (90, 1e9)):
    m = (tt.turn >= lo) & (tt.turn < hi)
    if m.sum():
        say("        median turning %3.0f-%-4s deg: %6d trips  pass rate %.2f  median error pass %.1f m / fail %.1f m"
            % (lo, "%.0f" % hi if hi < 1e8 else "up", m.sum(), tt.gate[m].mean(), tt.err[m & (tt.gate == 1)].median(), tt.err[m & (tt.gate == 0)].median()))

with open(O("v3_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))
say("\nWrote %ssummary.txt and five %s*.csv tables in" % (PRE, PRE), a.dir)
