r"""
check_bias_stability.py - does an unstable gyroscope offset explain poor dead reckoning across the cohort?

Run in the folder holding outage_windows_v3b.csv (pandas needed):   python check_bias_stability.py
Writes bias_stability_summary.txt (paste it back) and bias_stability_by_participant.csv. No coordinates.
"""
import os
import numpy as np, pandas as pd

here = os.path.dirname(os.path.abspath(__file__)); LOG = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.append(s)
pd.set_option("display.width", 200)
W = pd.read_csv(os.path.join(here, "outage_windows_v3b.csv"), dtype={"driver": str, "date": str, "trip": str},
                usecols=["driver", "date", "trip", "duration_s", "gate_pass", "gyro_gps_corr", "obd_interval_s", "gyro_bias_dps_win", "err_gyro+obd"])
x = W[W.duration_s == 60].rename(columns={"err_gyro+obd": "err", "gyro_bias_dps_win": "bias"})
T = x.groupby(["driver", "date", "trip"]).agg(n=("err", "size"), err=("err", "median"), bias_med=("bias", "median"), bias_sd=("bias", "std"),
                                              bias_iqr=("bias", lambda s: s.quantile(.75) - s.quantile(.25)), gate=("gate_pass", "first"),
                                              corr=("gyro_gps_corr", "first"), obd=("obd_interval_s", "first")).reset_index()
T = T[T.n >= 8].copy(); T["abs_bias"] = T.bias_med.abs()
say("trips with at least 8 windows of 60 s: %d from %d participants" % (len(T), T.driver.nunique()))
say("\nwithin-trip spread (IQR) of the gyro-offset estimates, deg/s: median %.3f, 75th pct %.3f, 90th pct %.3f, 99th pct %.3f"
    % tuple(T.bias_iqr.quantile([.5, .75, .9, .99])))
say("size of the offset |median|, deg/s: median %.2f, 90th pct %.2f, 99th pct %.2f" % tuple(T.abs_bias.quantile([.5, .9, .99])))
say("Spearman correlation with the trip's median 60 s error: spread %.2f | offset size %.2f | gyro-GPS correlation %.2f"
    % (T.bias_iqr.corr(T.err, method="spearman"), T.abs_bias.corr(T.err, method="spearman"), T["corr"].corr(T.err, method="spearman")))
say("\nmedian 60 s error by within-trip spread of the offset:")
for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1), (1, 99)):
    m = (T.bias_iqr >= lo) & (T.bias_iqr < hi)
    if m.sum():
        say("    spread %.1f-%-4s deg/s: %6d trips, %3d participants  median error %6.1f m   gate pass rate %.2f"
            % (lo, "%.1f" % hi if hi < 50 else "up", m.sum(), T.driver[m].nunique(), T.err[m].median(), T.gate[m].mean()))
say("\nscreening rules compared (trips kept, median error kept / removed, m):")
fast = T.obd <= 5
for nm, keep in (("gate as specified (corr >= 0.8, r2 >= 0.5)", T.gate == 1),
                 ("offset spread < 0.3 deg/s", T.bias_iqr < .3), ("offset spread < 0.2 deg/s", T.bias_iqr < .2),
                 ("corr >= 0.6 and spread < 0.3", (T["corr"] >= .6) & (T.bias_iqr < .3)),
                 ("gate and spread < 0.3", (T.gate == 1) & (T.bias_iqr < .3)),
                 ("gate and spread < 0.3, OBD interval <= 5 s", (T.gate == 1) & (T.bias_iqr < .3) & fast)):
    say("    %-46s keeps %5.1f%%   %6.1f / %6.1f" % (nm, 100 * keep.mean(), T.err[keep].median(), T.err[~keep].median()))
Pp = T.groupby("driver").agg(trips=("err", "size"), err60_med=("err", "median"), offset_med=("bias_med", "median"), spread_med=("bias_iqr", "median"),
                             gate_rate=("gate", "mean"), corr_med=("corr", "median"), obd_interval=("obd", "median")).round(3).sort_values("spread_med", ascending=False)
Pp.to_csv(os.path.join(here, "bias_stability_by_participant.csv"))
say("\nparticipants with the largest offset spread:\n" + Pp.head(10).to_string())
say("\nacross participants: Spearman of median spread with median error %.2f ; of offset size with median error %.2f"
    % (Pp.spread_med.corr(Pp.err60_med, method="spearman"), Pp.offset_med.abs().corr(Pp.err60_med, method="spearman")))
open(os.path.join(here, "bias_stability_summary.txt"), "w", encoding="utf-8").write("\n".join(LOG))
print("\nWrote bias_stability_summary.txt and bias_stability_by_participant.csv")
