r"""
make_figures.py - the four figures of the manuscript, as vector PDF files.

Reads (in --dir): outage_windows_v3b.csv, v3b_matched.csv, v3b_bounds_splits.csv, v3b_participant_cov.csv
(from batch_outage_test_v3b.py and analyze_v3.py) and v3b_bounds_splits_matched.csv (from analyze_matched_coverage.py).
The held-out medians of Fig. 4 are the values printed by confirm_bias_stability.py; pass them with --held-out if they differ.

    python make_figures.py
Writes fig1_error_by_outage_length.pdf, fig2_natural_vs_artificial_gaps.pdf, fig3_error_bounds.pdf, fig4_offset_stability.pdf.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="."); ap.add_argument("--suffix", default="_v3b")
ap.add_argument("--held-out", default="18.9,30.8,41.1,49.2,95.7,291.4", help="held-out median error (m) per offset-spread band, from confirm_bias_stability.py")
ap.add_argument("--held-out-trips", default="16,037")
a = ap.parse_args()
I = lambda n: os.path.join(a.dir, n); PRE = a.suffix.lstrip("_") + "_"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.linewidth": 0.8, "savefig.dpi": 400})
FOC = "#5B2A86"; ALT = "#B22222"; ALTD = "#8B1A1A"; GREY = "#9A9A9A"; DG = "#555555"; MG = "#6B6B6B"   # purple, red, dark red, grays

# ---------------- data ----------------
W = pd.read_csv(I("outage_windows%s.csv" % a.suffix), dtype={"driver": str, "date": str, "trip": str},
                usecols=["driver", "date", "trip", "duration_s", "err_gyro+obd", "err_causal", "gyro_bias_dps_win"]).rename(columns={"err_gyro+obd": "err_trip", "duration_s": "D"})
W["err_causal"] = pd.to_numeric(W.err_causal, errors="coerce")
Q = W.groupby("D")[["err_trip", "err_causal"]].quantile([.25, .5, .75]).unstack()
PM = W.groupby(["driver", "D"]).err_trip.median().unstack()
x60 = W[W.D == 60]
T = x60.groupby(["driver", "date", "trip"]).agg(n=("err_trip", "size"), err=("err_trip", "median"),
                                                iqr=("gyro_bias_dps_win", lambda s: s.quantile(.75) - s.quantile(.25))).reset_index()
T = T[T.n >= 8]
D = [30, 60, 120]

# ---------------- Fig. 1 ----------------
fig, ax = plt.subplots(figsize=(3.5, 2.9)); fig.subplots_adjust(left=0.165, right=0.97, bottom=0.15, top=0.91)
for _, g in PM.iterrows():
    ax.plot(D, g.reindex(D), color=GREY, lw=0.5, alpha=0.55, zorder=1)
ax.fill_between(D, [Q.loc[d, ("err_trip", .25)] for d in D], [Q.loc[d, ("err_trip", .75)] for d in D], color=FOC, alpha=0.15, lw=0, zorder=2)
mt = [Q.loc[d, ("err_trip", .5)] for d in D]; mc = [Q.loc[d, ("err_causal", .5)] for d in D]
ax.plot(D, mc, color=ALT, lw=1.4, ls=(0, (4, 2)), marker="s", ms=3.5, zorder=3); ax.plot(D, mt, color=FOC, lw=2, marker="o", ms=4.5, zorder=4)
ax.set_yscale("log"); ax.set_ylim(2.2, 1500); ax.set_xlim(24, 126); ax.set_xticks(D)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%gk" % (v / 1000) if v >= 1000 else "%g" % v)); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Outage length (s)"); ax.set_ylabel("Median error at end of outage (m)"); ax.set_title("Positioning Error Growth Across Participants")
ax.text(123, 3.6, "all outages, whole-trip calibration:\n%.1f m, %.0f m and %.0f m (band: middle half)" % tuple(mt), color=FOC, fontsize=8, va="center", ha="right")
ax.annotate("calibrated only on\ndata before the outage", (92, 58), xytext=(100, 17), color=ALTD, fontsize=8, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=ALTD, lw=0.5, shrinkB=2))
ax.text(27, 800, "gray: one participant each", color=MG, fontsize=8, ha="left", va="center")
fig.savefig(I("fig1_error_by_outage_length.pdf")); plt.close(fig)

# ---------------- Fig. 2 ----------------
M = pd.read_csv(I(PRE + "matched.csv")); M = M[M.error == "err_trip"].copy(); M["stratum"] = M.stratum.str.strip(); M = M.set_index("stratum")
rows = [("all", "All gaps", 0), ("OBD running (in the real gap)", "Speed stream running", 1), ("OBD paused (in the real gap)", "Speed stream paused", 1),
        ("slow device (in the real gap)", "Slow speed stream", 1), ("gap 10-12 s", "Gap 10-12 s", 2), ("gap 12-29 s", "Gap 12-29 s", 2), ("gap 29-39 s", "Gap 29-39 s", 2),
        ("gap 39-180 s", "Gap 39-180 s", 2), ("satellites before gap <= 5", "5 or fewer satellites", 3), ("satellites before gap >= 8", "8 or more satellites", 3),
        ("gap in first 3 min of trip", "First 3 min of trip", 4), ("gap after first 3 min", "Later in trip", 4)]
fig, ax = plt.subplots(figsize=(3.5, 3.4)); fig.subplots_adjust(left=0.50, right=0.97, bottom=0.13, top=0.92)
y = 0; ys = []; labs = []; prev = 0
for key, lab, grp_ in rows:
    if grp_ != prev:
        y -= 0.55; prev = grp_
    r = M.loc[key]; col = FOC if key == "all" else DG
    ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.6 if key == "all" else 1.0, solid_capstyle="butt"); ax.plot(r.ratio, y, "o" if key == "all" else "s", color=col, ms=6 if key == "all" else 4)
    ys.append(y); labs.append("%s (%s)" % (lab, format(int(r.pairs), ",")))
    if key == "all":
        ax.annotate("%.2f" % r.ratio, (r.ci_hi, y), xytext=(5, 0), textcoords="offset points", ha="left", va="center", color=FOC, fontsize=8)
    y -= 1
ax.axvline(1, color=MG, lw=0.8, ls=(0, (2, 2)), zorder=0)
ax.set_xscale("log"); ax.set_xlim(0.88, 3.1); ax.set_xticks([1, 1.5, 2, 3]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(ys); ax.set_yticklabels(labs); ax.set_ylim(min(ys) - 0.7, 0.8); ax.tick_params(axis="y", length=0); ax.set_xlabel("Error ratio, natural / artificial")
fig.text(0.02, 0.955, "Error Ratios for Natural and Matched Artificial Gaps", fontsize=9, ha="left", va="center")
fig.savefig(I("fig2_natural_vs_artificial_gaps.pdf")); plt.close(fig)

# ---------------- Fig. 3 ----------------
S = pd.read_csv(I(PRE + "bounds_splits.csv")); S = S[S.config == "trip"]; S2 = pd.read_csv(I(PRE + "bounds_splits_matched.csv")); S2 = S2[S2.config == "trip"]
PC = pd.read_csv(I(PRE + "participant_cov.csv"), dtype={"driver": str})
B = [("pool_dur", "Features, per length", FOC), ("pool", "Features, one quantile", FOC), ("covprop_conf", "Covariance, conformal", DG), ("dur_only", "Outage length only", DG),
     ("hcp", "Features, balanced", FOC), ("covprop", "Covariance, parametric", DG)]
fig = plt.figure(figsize=(7.2, 2.7)); axa = fig.add_axes([0.2, 0.2, 0.185, 0.63]); axb = fig.add_axes([0.545, 0.2, 0.165, 0.63]); axc = fig.add_axes([0.80, 0.2, 0.185, 0.63])
ax = axa
for i, (k, lab, col) in enumerate(B):
    w = S[k + "_w_win"].mean(); cv = 100 * S[k + "_cov_win"].mean(); y = -i
    ax.plot([0, w], [y, y], color=col, lw=0.8, zorder=2); ax.plot(w, y, "o", color=col, ms=5, zorder=3)
    ax.text(w + 10, y, "%.0f m" % w, va="center", ha="left", fontsize=7, color=col); ax.text(418, y, "%.1f" % cv, va="center", ha="right", fontsize=7, color=col)
ax.text(418, 0.85, "coverage (%)", va="center", ha="right", fontsize=7, color=MG)
ax.set_yticks([-i for i in range(6)]); ax.set_yticklabels([x[1] for x in B], fontsize=8); ax.tick_params(axis="y", length=0)
for t, (k, lab, col) in zip(ax.get_yticklabels(), B):
    t.set_color(col)
ax.set_xlim(0, 420); ax.set_ylim(-5.6, 1.3); ax.set_xticks([0, 100, 200, 300]); ax.set_xlabel("Median bound width (m)")
fig.text(0.012, 0.93, "a", fontsize=10, fontweight="bold", va="center"); fig.text(0.035, 0.93, "Error-Bound Width and Coverage", fontsize=9, va="center")
ax = axb; rng = np.random.default_rng(0)
grp = [("pool_cov_win", "Masked outages"), ("pool_cov_artificial_eqw", "Artificial gaps"), ("pool_cov_real_matched", "Natural gaps"), ("gapcal_pool_cov_real_matched", "Natural gaps,\nrecalibrated")]
for i, (k, lab) in enumerate(grp):
    v = 100 * S2[k].dropna().values; col = FOC if i < 3 else ALT; y = -i
    ax.scatter(v, y + rng.uniform(-.2, .2, len(v)), s=5, color=col, alpha=0.35, lw=0, zorder=2); ax.plot([np.mean(v)] * 2, [y - .32, y + .32], color=col, lw=2, zorder=3)
    ax.text(103.5, y, "%.1f" % np.mean(v), ha="left", va="center", fontsize=7, color=ALTD if i == 3 else FOC)
ax.axvline(90, color=MG, lw=0.8, ls=(0, (2, 2)), zorder=0)
ax.set_yticks([0, -1, -2, -3]); ax.set_yticklabels([g_[1] for g_ in grp], fontsize=8); ax.tick_params(axis="y", length=0); ax.set_ylim(-3.6, 0.6); ax.set_xlim(64, 110); ax.set_xticks([70, 80, 90, 100]); ax.set_xlabel("Coverage (%)")
fig.text(0.415, 0.93, "b", fontsize=10, fontweight="bold", va="center"); fig.text(0.438, 0.93, "Coverage Across Protocols", fontsize=9, va="center")
ax = axc
p = PC.sort_values("coverage").reset_index(drop=True); x = np.arange(1, len(p) + 1)
ax.scatter(x, 100 * p.coverage, s=9, color=FOC, zorder=3, lw=0); ax.axhline(90, color=MG, lw=0.8, ls=(0, (2, 2)), zorder=0); ax.text(len(p), 88.5, "90% target", color=MG, fontsize=7, ha="right", va="top")
ax.annotate("one trip only", (1, 100 * p.coverage[0]), xytext=(8, 100 * p.coverage[0]), fontsize=7, color=MG, va="center", ha="left", arrowprops=dict(arrowstyle="-", color=MG, lw=0.4, shrinkB=3))
ax.annotate("unstable gyro offset", (2, 100 * p.coverage[1]), xytext=(10, 62), fontsize=7, color=MG, va="center", ha="left", arrowprops=dict(arrowstyle="-", color=MG, lw=0.4, shrinkB=3))
ax.set_xlim(-1, len(p) + 2); ax.set_ylim(35, 102); ax.set_xticks([1, 10, 20, 30, 40, len(p)]); ax.set_xlabel("Participant, ranked"); ax.set_ylabel("Coverage (%)")
fig.text(0.735, 0.93, "c", fontsize=10, fontweight="bold", va="center"); fig.text(0.758, 0.93, "Participant-Level Coverage", fontsize=9, va="center")
fig.savefig(I("fig3_error_bounds.pdf")); plt.close(fig)

# ---------------- Fig. 4 ----------------
labs4 = ["<0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-1", "\u22651"]
T["b"] = pd.cut(T.iqr, [0, .1, .2, .3, .5, 1, 99], right=False, labels=labs4)
g = T.groupby("b", observed=True).err.agg(med="median", q1=lambda s: s.quantile(.25), q3=lambda s: s.quantile(.75)).reindex(labs4)
held = [float(v) for v in a.held_out.split(",")]; xx = np.arange(6)
fig, ax = plt.subplots(figsize=(3.5, 2.9)); fig.subplots_adjust(left=0.165, right=0.97, bottom=0.16, top=0.9)
ax.vlines(xx - 0.08, g.q1, g.q3, color=FOC, lw=1.2, zorder=2); ax.plot(xx - 0.08, g.med, "o", color=FOC, ms=5.5, zorder=3, label="trips used to choose the threshold")
ax.plot(xx + 0.12, held, "D", mfc="white", mec=ALT, color=ALT, ms=5, mew=1.2, zorder=3, label="%s held-out trips" % a.held_out_trips)
ax.axvline(2.5, color=MG, lw=0.8, ls=(0, (2, 2)), zorder=0); ax.text(2.44, 480, "threshold\n0.3 deg/s", color=MG, fontsize=7, ha="right", va="center", linespacing=0.95)
ax.set_yscale("log"); ax.set_ylim(8, 700); ax.set_xlim(-.5, 5.5); ax.set_xticks(xx); ax.set_xticklabels(labs4)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Spread of gyro offset within trip (deg/s)"); ax.set_ylabel("Median error after 60 s (m)")
fig.text(0.02, 0.955, "Gyroscope Offset Variability and Positioning Error", fontsize=9, ha="left", va="center")
ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
fig.savefig(I("fig4_offset_stability.pdf")); plt.close(fig)
print("wrote four figures in", os.path.abspath(a.dir))
