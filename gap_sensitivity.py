r"""
gap_sensitivity.py - three checks on the comparison of natural gaps with matched artificial gaps (whole-trip calibration).

  1. Natural gaps with and without a matched artificial gap: counts, composition, and the ratio reweighted to the
     gap-length and trip-phase distribution of all evaluated natural gaps.
  2. The ratio under increasingly strict indicators of reference quality, applied to natural gaps and their counterparts.
  3. The ratio when an independent two-dimensional Gaussian error of given RMS is added to the reference endpoints of the
     artificial gaps only, or of both kinds of gap.

Run in the folder holding outage_gaps_v3b.csv:
    python gap_sensitivity.py
Writes gap_sensitivity_summary.txt, reference_quality_subsets.csv and reference_sensitivity.csv. No coordinates.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="."); ap.add_argument("--suffix", default="_v3b"); a = ap.parse_args()
LOG = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.append(s)

KEY = ["driver", "date", "trip", "gap_id"]
G0 = pd.read_csv(os.path.join(a.dir, "outage_gaps%s.csv" % a.suffix), dtype={"driver": str, "date": str, "trip": str}, low_memory=False).rename(columns={"err_gyro+obd": "e"})
say("natural gaps recorded %d; with an IMU interruption over 2 s (excluded) %d" % ((G0.kind == "real").sum(), ((G0.kind == "real") & (G0.imu_gap_in_gap_s > 2)).sum()))
G = G0[(G0.imu_gap_in_gap_s <= 2) & G0.e.notna()].copy(); G["gid"] = G.groupby(KEY).ngroup()
R = G[G.kind == "real"].set_index("gid").copy(); P = G[G.kind == "placebo"].copy()
R["matched"] = R.index.isin(P.gid.unique())


def stat(Rs, Ps, er=None, ep=None, B=2000, seed=0):
    """exp(mean over natural gaps of [log(1+e) - mean log(1+e) of its artificial gaps]) with a participant-resampled interval."""
    er = Rs.e.values if er is None else er; ep = Ps.e.values if ep is None else ep
    pl = pd.Series(np.log1p(ep)).groupby(Ps.gid.values).mean()
    d = (pd.Series(np.log1p(er), index=Rs.index).reindex(pl.index) - pl).dropna()
    u, inv = np.unique(Rs.driver.reindex(d.index).values, return_inverse=True)
    sums = np.bincount(inv, weights=d.values); cnt = np.bincount(inv); rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(u), (B, len(u))); bs = np.exp(sums[ix].sum(1) / cnt[ix].sum(1))
    return np.exp(d.mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d), len(u)


# ---------------- 1. matched and unmatched natural gaps ----------------
say("\n[1] natural gaps with and without a matched artificial gap")
say("    evaluated %d (participants %d); matched %d; unmatched %d" % (len(R), R.driver.nunique(), R.matched.sum(), (~R.matched).sum()))
R["band"] = pd.cut(R.gap_s, [0, 10, 12, 29, 39, 180], labels=["<=10", "(10,12]", "(12,29]", "(29,39]", "(39,180]"])
R["early"] = R.start_s < 180
say(pd.crosstab(R.band, R.matched).to_string())
say("    median error (m): matched %.1f, unmatched %.1f" % (R[R.matched].e.median(), R[~R.matched].e.median()))
say("    in the first 3 min of the trip: matched %.0f%%, unmatched %.0f%%" % (100 * R[R.matched].early.mean(), 100 * R[~R.matched].early.mean()))
ns = R[R.obd_interval_s <= 5]
say("    OBD interrupted over 10 s (devices with OBD interval <= 5 s): matched %.0f%%, unmatched %.0f%%"
    % (100 * (ns[ns.matched].obd_gap_in_gap_s > 10).mean(), 100 * (ns[~ns.matched].obd_gap_in_gap_s > 10).mean()))
b = R[R.band == "(29,39]"]
say("    gaps of (29,39] s: median error matched %.1f m, unmatched %.1f m (%d unmatched)" % (b[b.matched].e.median(), b[~b.matched].e.median(), (~b.matched).sum()))
P["lg"] = np.log1p(P.e); R["d"] = np.log1p(R.e) - P.groupby("gid").lg.mean().reindex(R.index)


def ratio(df, reweight):
    m = df[df.matched]
    if not reweight:
        return np.exp(m.d.mean())
    cell = m.groupby(["band", "early"], observed=True).d.mean(); wt = df.groupby(["band", "early"], observed=True).size().reindex(cell.index).fillna(0)
    return np.exp((cell * wt).sum() / wt.sum())


rng = np.random.default_rng(1); drv = R.driver.unique(); grp = {k: v for k, v in R.groupby("driver")}; b1 = []; b2 = []
for _ in range(2000):
    s = pd.concat([grp[k] for k in rng.choice(drv, len(drv))]); b1.append(ratio(s, False)); b2.append(ratio(s, True))
say("    ratio on matched gaps %.2f (%.2f-%.2f); reweighted to all evaluated natural gaps %.2f (%.2f-%.2f)"
    % (ratio(R, False), *np.percentile(b1, [2.5, 97.5]), ratio(R, True), *np.percentile(b2, [2.5, 97.5])))

# ---------------- 2. reference-quality subsets ----------------
say("\n[2] ratio under reference-quality conditions (applied to natural gaps and their artificial gaps)")
OUT = []
def subset(name, cond):
    Rs = R[cond(R)]; Ps = P[cond(P) & P.gid.isin(Rs.index)]; r = stat(Rs, Ps); OUT.append((name,) + r)
    say("    %-66s %.2f (%.2f-%.2f)  pairs %d  participants %d" % ((name,) + r))
subset("all matched gaps", lambda d: pd.Series(True, index=d.index))
for k in (8, 10):
    subset("at least %d satellites before and after" % k, lambda d, k=k: (d.nsat_before >= k) & (d.nsat_after >= k))
subset("at least 8 satellites, step inconsistency <= 1 m, speed residual <= 2 km/h", lambda d: (d.nsat_before >= 8) & (d.nsat_after >= 8) & (d.pre_pos_incons_m <= 1) & (d.pre_speed_resid_kmh <= 2))
subset("at least 10 satellites, same consistency limits", lambda d: (d.nsat_before >= 10) & (d.nsat_after >= 10) & (d.pre_pos_incons_m <= 1) & (d.pre_speed_resid_kmh <= 2))
say("    fewer than 8 satellites after the gap: natural %.0f%%, artificial %.0f%%" % (100 * (R.nsat_after < 8).mean(), 100 * (P.nsat_after < 8).mean()))

# ---------------- 3. assumed reference error ----------------
say("\n[3] ratio with an added reference error (2-D Gaussian of given RMS, mean of 20 realizations)")
def perturb(e, r, rng):
    n = rng.normal(0, r / np.sqrt(2), (len(e), 2)); return np.hypot(e + n[:, 0], n[:, 1])
rows = []
for r in (0, 1, 3, 5, 10, 15, 20):
    res = {"artificial_only": [], "both": []}
    for k in range(20 if r else 1):
        g = np.random.default_rng(100 + k)
        res["both"].append(stat(R, P, perturb(R.e.values, r, g), perturb(P.e.values, r, g), seed=k)[:3])
        res["artificial_only"].append(stat(R, P, None, perturb(P.e.values, r, g), seed=k)[:3])
    for nm, v in res.items():
        v = np.mean(v, axis=0); rows.append((r, nm) + tuple(np.round(v, 3)))
    say("    %4.0f m   artificial gaps only %.2f (%.2f-%.2f)   both kinds %.2f (%.2f-%.2f)" % ((r,) + rows[-2][2:] + rows[-1][2:]))
pd.DataFrame(rows, columns=["added_reference_error_rms_m", "applied_to", "ratio", "ci_lo", "ci_hi"]).to_csv(os.path.join(a.dir, "reference_sensitivity.csv"), index=False)
pd.DataFrame(OUT, columns=["subset", "ratio", "ci_lo", "ci_hi", "pairs", "participants"]).round(3).to_csv(os.path.join(a.dir, "reference_quality_subsets.csv"), index=False)
with open(os.path.join(a.dir, "gap_sensitivity_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))
