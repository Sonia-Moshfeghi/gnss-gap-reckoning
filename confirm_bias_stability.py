r"""
confirm_bias_stability.py - out-of-sample check of the gyro-offset stability criterion.

The 0.3 deg/s threshold was chosen on the trips of the v3b run. This script applies it, unchanged, to trips of the
earlier full run that were NOT in the v3b run.

Run in the folder holding outage_windows_full.csv and outage_trips_v3b.csv (pandas needed):
    python confirm_bias_stability.py
Writes confirm_bias_summary.txt (paste it back). No coordinates.
"""
import os
import numpy as np, pandas as pd

THR = 0.3
here = os.path.dirname(os.path.abspath(__file__)); LOG = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.append(s)
STR = {"driver": str, "date": str, "trip": str}
COLS = ["driver", "date", "trip", "duration_s", "gate_pass", "gyro_gps_corr", "obd_interval_s", "gyro_bias_dps_win", "err_gyro+obd"]
used = pd.read_csv(os.path.join(here, "outage_trips_v3b.csv"), dtype=STR)
used = set(zip(used.date[used.status == "ok"], used.trip[used.status == "ok"]))
print("reading outage_windows_full.csv (large) ...", flush=True)
parts = []
for ch in pd.read_csv(os.path.join(here, "outage_windows_full.csv"), dtype=STR, usecols=COLS, chunksize=500000):
    parts.append(ch[ch.duration_s == 60])
x = pd.concat(parts, ignore_index=True).rename(columns={"err_gyro+obd": "err", "gyro_bias_dps_win": "bias"})
T = x.groupby(["driver", "date", "trip"]).agg(n=("err", "size"), err=("err", "median"), bias_iqr=("bias", lambda s: s.quantile(.75) - s.quantile(.25)),
                                              abs_bias=("bias", lambda s: abs(s.median())), gate=("gate_pass", "first"),
                                              corr=("gyro_gps_corr", "first"), obd=("obd_interval_s", "first")).reset_index()
T = T[T.n >= 16]                                   # the full run started a window every 15 s, so 16 windows = the same span as 8 in v3b
n0 = len(T); T = T.drop_duplicates(["date", "trip"])            # a trip stored under two participant folders counts once
inv3b = np.array([(d, t) in used for d, t in zip(T.date, T.trip)])
say("trips in the full run with enough 60 s windows: %d (%d after removing trips stored twice)" % (n0, len(T)))
say("of these, in the v3b run (threshold was chosen on them): %d ; NOT in the v3b run (used below): %d from %d participants"
    % (inv3b.sum(), (~inv3b).sum(), T.driver[~inv3b].nunique()))
H = T[~inv3b].copy()

say("\nheld-out trips: Spearman correlation with the trip's median 60 s error: offset spread %.2f | offset size %.2f | gyro-GPS correlation %.2f"
    % (H.bias_iqr.corr(H.err, method="spearman"), H.abs_bias.corr(H.err, method="spearman"), H["corr"].corr(H.err, method="spearman")))
say("\nheld-out trips: median 60 s error by within-trip spread of the offset:")
for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1), (1, 99)):
    m = (H.bias_iqr >= lo) & (H.bias_iqr < hi)
    if m.sum():
        say("    spread %.1f-%-4s deg/s: %6d trips, %3d participants  median error %6.1f m" % (lo, "%.1f" % hi if hi < 50 else "up", m.sum(), H.driver[m].nunique(), H.err[m].median()))
say("\nheld-out trips: screening rules, thresholds fixed beforehand (trips kept, median error kept / removed, m):")
for nm, keep in (("pre-specified rule (corr >= 0.8, r2 >= 0.5)", H.gate == 1), ("offset spread < %.1f deg/s" % THR, H.bias_iqr < THR),
                 ("both", (H.gate == 1) & (H.bias_iqr < THR))):
    say("    %-44s keeps %5.1f%%   %6.1f / %6.1f   ratio %.2f" % (nm, 100 * keep.mean(), H.err[keep].median(), H.err[~keep].median(), H.err[~keep].median() / H.err[keep].median()))
# does the criterion work within participants, or only between them?
rows = []
for d, g in H.groupby("driver"):
    k = g.bias_iqr < THR
    if k.sum() >= 10 and (~k).sum() >= 10:
        rows.append((d, k.mean(), g.err[k].median(), g.err[~k].median()))
if rows:
    R = pd.DataFrame(rows, columns=["driver", "kept_share", "kept_m", "removed_m"])
    say("\nwithin participants (those with at least 10 held-out trips on each side of the threshold): %d participants; removed trips are worse in %d; median ratio removed/kept %.2f"
        % (len(R), (R.removed_m > R.kept_m).sum(), (R.removed_m / R.kept_m).median()))
Pp = H.groupby("driver").agg(trips=("err", "size"), err=("err", "median"), spread=("bias_iqr", "median"))
Pp = Pp[Pp.trips >= 20]
say("across participants with at least 20 held-out trips (%d): Spearman of median spread with median error %.2f ; participants with median spread >= %.1f: %s"
    % (len(Pp), Pp.spread.corr(Pp.err, method="spearman"), THR, ", ".join("%s (%.0f m)" % (i, r.err) for i, r in Pp[Pp.spread >= THR].iterrows()) or "none"))
open(os.path.join(here, "confirm_bias_summary.txt"), "w", encoding="utf-8").write("\n".join(LOG))
print("\nWrote confirm_bias_summary.txt")
