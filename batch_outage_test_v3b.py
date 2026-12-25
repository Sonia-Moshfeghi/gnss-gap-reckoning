r"""
batch_outage_test_v3b.py - dead reckoning across GNSS position gaps, version 3b.

Changes from version 3: (1) the 'causal' and 'hist' calibrations now carry a gyro-bias estimate (from data before the
outage, or from earlier trips) for outages where no fresh estimate is available - version 3 used zero there;
(2) a trip stored under two participant folders is assigned to one participant before trips are sampled.

New in this version
  * Three calibration configurations, evaluated on the same outages:
        trip    mounting, clock offsets and forward axis fitted on the whole trip (offline reconstruction)
        causal  the same quantities fitted only on data recorded before the outage (refreshed at checkpoints)
        hist    the same quantities taken from earlier trips of the same device
    In all three, gyro bias, accelerometer bias and OBD scale come from data before the outage.
  * Matched artificial gaps ("placebo"): for every real gap, up to 4 artificial gaps in the same trip with the
    same gap length, the same start rule and the same endpoint rule, placed where positioning was continuous.
  * Fix-quality measures before each gap (satellites, fix count, speed and position consistency).
  * Quantities for a covariance-propagation bound (first-order sensitivities of the end position) and the
    east/north error components.
  * A device-history quality score from the previous trips of the same device (usable before a trip starts).
  * Trips stored under two participant folders are processed once.
  * Masked windows start every 30 s (30, 60, 120 s long). Trips are processed in date order per participant.

Input : gyro_cohort_trips.csv (from scan_gyro_cohort.py), same folder as this script.
Output: outage_trips_v3b.csv, outage_windows_v3b.csv, outage_gaps_v3b.csv  (error statistics only - no coordinates)

Run (numpy only):
    python batch_outage_test_v3b.py                      up to 300 trips per participant, about 3-5 hours
    python batch_outage_test_v3b.py --per-driver 20      quick test, about 10 minutes
    python batch_outage_test_v3b.py --per-driver 0       every trip
"""
import argparse, csv, json, os, random, sys, time, zlib
from collections import defaultdict, deque
from datetime import date
import numpy as np

DT = 0.1
DURS = (30, 60, 120)
STEP = 30.0
R_E = 6371000.0
G0 = 9.80665
GATE_CORR, GATE_R2 = 0.8, 0.5
NPLACEBO = 4
TRIP_MODES = ["hold", "gyro+obd", "gyro+obd_interp", "gyro+accel_only", "gyro+true_speed", "obd+true_hd"]
K10 = np.ones(10) / 10
K20 = np.ones(20) / 20


def ts_epoch(s):
    d = date(int(s[0:4]), int(s[5:7]), int(s[8:10])).toordinal()
    tail = s[17:]
    n = 0
    while n < len(tail) and (tail[n].isdigit() or tail[n] == "."):
        n += 1
    return d * 86400.0 + int(s[11:13]) * 3600 + int(s[14:16]) * 60 + float(tail[:n])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def lines(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    yield json.loads(ln)
                except ValueError:
                    continue


def load_imu(path):
    t, a, g = [], [], []
    for r in lines(path):
        if not isinstance(r, dict) or "gyro" not in r or "acc" not in r:
            if not t:
                return None
            continue
        try:
            t.append(ts_epoch(r["@ts"]))
            a.append((float(r["acc"]["x"]), float(r["acc"]["y"]), float(r["acc"]["z"])))
            g.append((float(r["gyro"]["x"]), float(r["gyro"]["y"]), float(r["gyro"]["z"])))
        except (KeyError, TypeError, ValueError):
            if len(a) > len(t): a.pop()
            if len(t) > len(a): t.pop()
            continue
    if len(t) < 500:
        return None
    t = np.array(t); o = np.argsort(t)
    return t[o], np.array(a, float)[o], np.array(g, float)[o]


def load_obd_speed(path):
    t, v = [], []
    for r in lines(path):
        if isinstance(r, dict) and r.get("@t") == "obd.speed":
            try:
                tt = ts_epoch(r["@ts"]); vv = float(r["value"])
            except (KeyError, TypeError, ValueError):
                continue
            t.append(tt); v.append(vv)
    t = np.array(t); v = np.array(v)
    o = np.argsort(t)
    return t[o], v[o]


def load_gps(path):
    rows = []
    for r in lines(path):
        try:
            u = r["utc"]
            tu = int(u[0:2]) * 3600 + int(u[3:5]) * 60 + float(u[6:])
            c = float(r["cog"]); cdeg = np.floor(c) + (c - np.floor(c)) * 100.0 / 60.0   # DDD.MM -> degrees
            lat = float(r["loc"]["lat"]); lon = float(r["loc"]["lon"])
            if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                continue
            rows.append((ts_epoch(r["@ts"]), tu, lat, lon, float(r["sog"]), cdeg, float(r.get("nsat", 0) or 0)))
        except (KeyError, TypeError, ValueError):
            continue
    return np.array(rows, float) if rows else np.zeros((0, 7))


def best_lag(tq, y, T, x, lo, hi, step=0.1):
    best = (0.0, 0.0)
    if len(tq) < 3 or np.std(y) < 1e-9:
        return best
    for L in np.arange(lo, hi + 1e-9, step):
        xi = np.interp(tq + L, T, x)
        if xi.std() < 1e-9:
            continue
        c = np.corrcoef(y, xi)[0, 1]
        if abs(c) > abs(best[0]):
            best = (c, L)
    return best


def max_dt(arr, s, e):
    i0 = max(int(np.searchsorted(arr, s)) - 1, 0); i1 = min(int(np.searchsorted(arr, e)) + 1, len(arr))
    seg = np.concatenate([[s], np.clip(arr[i0:i1], s, e), [e]])
    return float(np.diff(seg).max())


class Raw(object):
    pass


def load_trip(acc_path, obd_path, gps_path):
    imu = load_imu(acc_path)
    if imu is None:
        return "no_gyro_or_short_imu"
    tA, aa, ga = imu
    E = tA[0]; tA = tA - E
    St, Sv = load_obd_speed(obd_path)
    if len(St) < 3:
        return "no_obd_speed"
    gp = load_gps(gps_path)
    if len(gp) < 120:
        return "gps_under_120_fixes"
    R = Raw()
    R.tA = tA; R.St = St - E; R.Sv = Sv
    R.T = np.arange(0.0, tA[-1], DT)
    th = gp[:, 0] - E
    off = ((gp[:, 0] % 86400.0 - gp[:, 1] + 43200.0) % 86400.0) - 43200.0
    tgb = th - off                                             # receiver (UTC) time, up to one constant
    _, ui = np.unique(np.round(tgb, 2), return_index=True)
    gp = gp[ui]; th = th[ui]; off = off[ui]; tgb = tgb[ui]
    tg0 = tgb + np.median(off) - 0.5
    keep = (tg0 > 0) & (tg0 < R.T[-1] - 1)
    gp = gp[keep]; R.th = th[keep]; R.off = off[keep]; R.tgb = tgb[keep]
    if len(R.tgb) < 120:
        return "gps_outside_imu_span"
    R.sog = gp[:, 4]; R.c = np.radians(gp[:, 5]); R.nsat = gp[:, 6]
    la0 = np.radians(gp[0, 2])
    R.Ee = np.radians(gp[:, 3] - gp[0, 3]) * np.cos(la0) * R_E; R.Nn = np.radians(gp[:, 2] - gp[0, 2]) * R_E
    R.A3 = np.stack([np.interp(R.T, tA, aa[:, k]) for k in range(3)], axis=1) * G0
    R.G3 = np.stack([np.interp(R.T, tA, np.radians(ga[:, k])) for k in range(3)], axis=1)
    R.obd_int = float(np.median(np.diff(R.St)))
    R.imu_hz = len(tA) / tA[-1]
    return R


def calibrate(R, t_end=None, step=0.1):
    """Mounting, clock and forward-axis calibration from data recorded before t_end (None = whole trip)."""
    T = R.T
    n_end = len(T) if t_end is None else min(len(T), int(t_end / DT))
    if n_end < 300:
        return None
    g = np.median(R.A3[:n_end], axis=0); gn = np.linalg.norm(g)
    if gn < 1.0:
        return None
    gh = g / gn
    w = -(R.G3 @ gh)
    mfix = np.ones(len(R.tgb), bool) if t_end is None else (R.th < t_end)
    if mfix.sum() < 20:
        return None
    moff = float(np.median(R.off[mfix]))
    tg = R.tgb + moff - 0.5
    sog, c = R.sog, R.c
    dtf = np.diff(tg)
    mv = (sog[1:] > 10) & (sog[:-1] > 10) & (dtf < 1.6) & (dtf > 0.3) & mfix[1:]
    hr = wrap(np.diff(c)) / np.where(dtf > 0, dtf, 1.0); tm = (tg[1:] + tg[:-1]) / 2
    w_s = np.convolve(w, K10, mode="same")
    corr, lag, sign = 0.0, 0.0, 1.0
    if mv.sum() >= 30 and hr[mv].std() > 0.003:
        corr, lag = best_lag(tm[mv], hr[mv], T, w_s, -2.5, 2.5, step)
        if abs(corr) < 0.5:
            lag = 0.0
        elif corr < 0:
            sign = -1.0
    tg = tg + lag
    bias = 0.0                                                   # gyro bias from the fixes available to this calibration
    mv2 = mv & (sog[1:] > 10)
    if mv2.sum() >= 30:
        Wc_ = np.concatenate([[0.0], np.cumsum(sign * w) * DT]); Tc_ = np.arange(len(Wc_)) * DT
        dW = np.interp(tg[1:], Tc_, Wc_) - np.interp(tg[:-1], Tc_, Wc_)
        bias = float((dW[mv2] - wrap(np.diff(c))[mv2]).sum() / dtf[mv2].sum())
    lagS = 0.0
    mS = np.ones(len(R.St), bool) if t_end is None else (R.St < t_end)
    if R.obd_int <= 5 and mS.sum() >= 10 and R.Sv[mS].std() > 1:
        cs, lagS = best_lag(tg[mfix], sog[mfix], R.St[mS], R.Sv[mS], -3.0, 3.0, step)
        if cs < 0.9:
            lagS = 0.0
    vo = np.interp(tg, R.St - lagS, R.Sv); mk = (sog > 10) & (vo > 5) & mfix
    sc = float(np.clip((sog[mk] * vo[mk]).sum() / (vo[mk] ** 2).sum(), 0.85, 1.15)) if mk.sum() >= 20 else 1.0
    n = len(tg)
    idx = np.clip(np.searchsorted(tg, T), 1, n - 1)
    gvalid = (T >= tg[0]) & (T <= tg[-1]) & ((tg[idx] - tg[idx - 1]) <= 3.0)
    vg = np.interp(T, tg, sog / 3.6)
    dvg = np.gradient(np.convolve(vg, K20, mode="same"), DT)
    m = gvalid & (vg > 3); m[n_end:] = False
    e1 = np.cross(gh, [1.0, 0.0, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(gh, e1)
    H = (R.A3 - g) @ np.c_[e1, e2]
    fvec = np.zeros(3); c0 = 0.0; r2 = float("nan")
    if m.sum() >= 300:
        Xs = np.c_[np.convolve(H[:, 0], K10, mode="same"), np.convolve(H[:, 1], K10, mode="same"), np.ones(len(T))]
        cf = np.linalg.lstsq(Xs[m], dvg[m], rcond=None)[0]
        fvec = cf[0] * e1 + cf[1] * e2; c0 = float(cf[2])
        p = Xs[m] @ cf; den = ((dvg[m] - dvg[m].mean()) ** 2).sum()
        r2 = float(1 - ((dvg[m] - p) ** 2).sum() / den) if den > 0 else float("nan")
    return dict(g=g, gh=gh, sign=sign, corr=float(abs(corr)), lag=float(lag), moff=moff, lagS=float(lagS), sc=sc,
                fvec=fvec, c0=c0, r2=r2, bias=bias)


class Ctx(object):
    """Dead reckoning under one calibration."""

    def __init__(self, R, cal):
        self.R = R; T = R.T; self.cal = cal
        self.w = cal["sign"] * -(R.G3 @ cal["gh"])
        self.w_s = np.convolve(self.w, K10, mode="same")
        self.Wc = np.concatenate([[0.0], np.cumsum(self.w) * DT]); self.Tc = np.arange(len(self.Wc)) * DT
        self.Wa = np.concatenate([[0.0], np.cumsum(np.abs(self.w_s)) * DT])
        self.tg = R.tgb + cal["moff"] - 0.5 + cal["lag"]
        tg = self.tg; self.n = len(tg)
        idx = np.clip(np.searchsorted(tg, T), 1, self.n - 1)
        self.gvalid = (T >= tg[0]) & (T <= tg[-1]) & ((tg[idx] - tg[idx - 1]) <= 3.0)
        self.vg = np.interp(T, tg, R.sog / 3.6); self.hg = np.interp(T, tg, np.unwrap(R.c))
        self.dvg = np.gradient(np.convolve(self.vg, K20, mode="same"), DT)
        self.St = R.St - cal["lagS"]; St = self.St
        self.vo_fix = np.interp(tg, St, R.Sv)
        self.v_int = np.interp(T, St, R.Sv) / 3.6
        j = np.searchsorted(St, T, side="right") - 1
        self.ka = np.where(j >= 0, np.clip(np.round(St[np.clip(j, 0, None)] / DT).astype(int), 0, len(T) - 1), -1)
        self.sv_at = np.where(j >= 0, R.Sv[np.clip(j, 0, None)] / 3.6, 0.0)
        self.along = (R.A3 - cal["g"]) @ cal["fvec"] + cal["c0"]
        self.Ac = np.concatenate([[0.0], np.cumsum(self.along) * DT])
        self.dtf = np.diff(tg)
        self.mv = (R.sog[1:] > 10) & (R.sog[:-1] > 10) & (self.dtf < 1.6) & (self.dtf > 0.3)
        self.hr = wrap(np.diff(R.c)) / np.where(self.dtf > 0, self.dtf, 1.0); self.tm = (tg[1:] + tg[:-1]) / 2
        self.b_glob = float(cal.get("bias", 0.0))

    def ref(self, t):
        tg = self.tg; R = self.R
        i = int(np.searchsorted(tg, t))
        if i <= 0 or i >= self.n or tg[i] - tg[i - 1] > 3.0:
            return None
        f = (t - tg[i - 1]) / (tg[i] - tg[i - 1])
        return (R.Ee[i - 1] + f * (R.Ee[i] - R.Ee[i - 1]), R.Nn[i - 1] + f * (R.Nn[i] - R.Nn[i - 1]),
                R.sog[i - 1] + f * (R.sog[i] - R.sog[i - 1]), R.c[i - 1] + f * wrap(R.c[i] - R.c[i - 1]),
                min(R.nsat[i - 1], R.nsat[i]))

    def calib(self, s):
        bw = self.b_glob
        a, b = self.ref(s - 30), self.ref(s)
        if a and b and a[2] > 10 and b[2] > 10:
            gd = float(np.interp(s, self.Tc, self.Wc) - np.interp(s - 30, self.Tc, self.Wc))
            bw = -wrap(b[3] - a[3] - gd) / 30.0
        ks = slice(max(0, int(round((s - 60) / DT))), max(0, int(round(s / DT))))
        mm = self.gvalid[ks]
        bl = float((self.dvg[ks][mm] - self.along[ks][mm]).mean()) if mm.sum() >= 200 else 0.0
        tg = self.tg
        fx = (tg >= s - 120) & (tg < s) & (self.R.sog > 10) & (self.vo_fix > 5)
        sc = float(np.clip((self.R.sog[fx] * self.vo_fix[fx]).sum() / (self.vo_fix[fx] ** 2).sum(), 0.85, 1.15)) if fx.sum() >= 20 else self.cal["sc"]
        return bw, bl, sc

    def head0(self, s, bw):
        tg = self.tg
        m = (tg >= s - 10) & (tg <= s + 1e-6) & (self.R.sog > 10)
        if m.sum() < 3:
            return None
        hh = self.R.c[m] + (float(np.interp(s, self.Tc, self.Wc)) - np.interp(tg[m], self.Tc, self.Wc)) - bw * (s - tg[m])
        est = hh[-1] + float(np.median(wrap(hh - hh[-1])))
        return est, int(m.sum()), float(np.degrees(1.4826 * np.median(np.abs(wrap(hh - est)))))

    def pre_corr(self, s):
        m = self.mv & (self.tm >= s - 120) & (self.tm < s)
        if m.sum() < 20 or self.hr[m].std() < 0.003:
            return ""
        x = np.interp(self.tm[m], self.R.T, self.w_s)
        return "" if x.std() < 1e-9 else round(float(abs(np.corrcoef(self.hr[m], x)[0, 1])), 3)

    def dr(self, s, D, modes, full=False):
        R = self.R; T = R.T
        r0 = self.ref(s)
        if r0 is None:
            return None
        k0 = int(round(s / DT)); nn = int(round(D / DT))
        if k0 < 0 or k0 + nn >= len(T) or nn < 5:
            return None
        bw, bl, sc = self.calib(s)
        k = np.arange(k0, k0 + nn); tt = T[k] - T[k0]
        v0 = r0[2] / 3.6; h0 = r0[3]
        hf = self.head0(s, bw)
        hgy = (h0 if hf is None else hf[0]) + (self.Wc[k] - self.Wc[k0]) - bw * tt
        ft = dict(hd_fit_resid_deg="" if hf is None else round(hf[2], 2), pre_corr=self.pre_corr(s))
        if full:
            ft.update(net_turn_deg=round(float(np.degrees(abs(self.Wc[k[-1]] - self.Wc[k0] - bw * tt[-1]))), 1),
                      abs_turn_deg=round(float(np.degrees(self.Wa[k[-1]] - self.Wa[k0])), 1),
                      gyro_bias_dps_win=round(float(np.degrees(bw)), 3), obd_scale_win=round(sc, 4),
                      imu_max_dt_s=round(max_dt(R.tA, s, s + D), 2), obd_max_dt_s=round(max_dt(self.St, s, s + D), 2))
        out = {}
        for md in modes:
            h = hgy
            if md == "hold":
                v = np.full(nn, v0); h = np.full(nn, h0)
            elif md == "gyro+obd":
                use = self.ka[k] >= k0; an = np.where(use, self.ka[k], k0)
                v = np.maximum(0.0, np.where(use, self.sv_at[k] * sc, v0) + self.Ac[k] - self.Ac[an] + bl * (T[k] - T[an]))
                if full:
                    sh, ch = np.sin(h), np.cos(h)
                    ft.update(dr_dist_m=round(float(v.sum() * DT), 1), stop_frac=round(float((v < 0.5).mean()), 3),
                              Jpsi_e=round(float((v * ch).sum() * DT), 2), Jpsi_n=round(float(-(v * sh).sum() * DT), 2),
                              Jb_e=round(float(-(v * tt * ch).sum() * DT), 1), Jb_n=round(float((v * tt * sh).sum() * DT), 1),
                              Js_e=round(float((v * sh).sum() * DT), 2), Js_n=round(float((v * ch).sum() * DT), 2))
            elif md == "gyro+obd_interp":
                v = self.v_int[k] * sc
            elif md == "gyro+accel_only":
                v = np.maximum(0.0, v0 + self.Ac[k] - self.Ac[k0] + bl * tt)
            elif md == "gyro+true_speed":
                v = self.vg[k]
            else:
                v = self.v_int[k] * sc; h = self.hg[k]
            out[md] = (r0[0] + float((v * np.sin(h)).sum()) * DT, r0[1] + float((v * np.cos(h)).sum()) * DT)
        return out, float(self.vg[k].sum() * DT), ft


def causal_checkpoint(s):
    if s < 60:
        return None
    return float(int(s // 60) * 60) if s < 300 else 300.0 + float(int((s - 300) // 180) * 180)


def hist_cal(H, R):
    """Calibration from earlier trips of the same device; the clock offset comes from this trip's first fixes."""
    if len(H) < 2:
        return None
    gh = np.median([h["gh"] for h in H], axis=0); nrm = np.linalg.norm(gh)
    if nrm < 1e-6:
        return None
    return dict(g=np.median([h["g"] for h in H], axis=0), gh=gh / nrm, sign=1.0 if sum(h["sign"] for h in H) >= 0 else -1.0,
                corr=float(np.median([h["corr"] for h in H])), lag=float(np.median([h["lag"] for h in H])),
                moff=float(np.median(R.off[:30])), lagS=float(np.median([h["lagS"] for h in H])),
                sc=float(np.median([h["sc"] for h in H])), fvec=np.median([h["fvec"] for h in H], axis=0),
                c0=float(np.median([h["c0"] for h in H])), r2=float(np.median([h["r2"] for h in H])),
                bias=float(np.median([h["bias"] for h in H])))


def process_trip(R, hc, seed):
    info = dict(status="ok")
    ct = calibrate(R)
    if ct is None:
        return dict(status="calibration_failed"), [], [], None
    TR = Ctx(R, ct)
    HI = Ctx(R, hc) if hc is not None else None
    cache = {}

    def causal_ctx(s):
        cp = causal_checkpoint(s)
        if cp is None:
            return None
        if cp not in cache:
            cc = calibrate(R, t_end=cp, step=0.25)
            cache[cp] = Ctx(R, cc) if cc is not None else None
        return cache[cp]

    tg = TR.tg; n = TR.n; dtf = TR.dtf; sog = R.sog; nsat = R.nsat
    r2 = ct["r2"]
    info.update(imu_hz=round(R.imu_hz, 2), tilt_deg=round(float(np.degrees(np.arccos(min(1.0, abs(ct["gh"][2]))))), 1),
                gyro_gps_corr=round(ct["corr"], 3), gps_lag_s=round(ct["lag"], 1), sign_flipped=int(ct["sign"] < 0),
                obd_interval_s=round(R.obd_int, 2), obd_lag_s=round(ct["lagS"], 1), obd_scale=round(ct["sc"], 4),
                accel_fit_r2=round(r2, 3) if r2 == r2 else "", gate_pass=int(ct["corr"] >= GATE_CORR and r2 == r2 and r2 >= GATE_R2))
    if hc is not None:
        info.update(hist_tilt_diff_deg=round(float(np.degrees(np.arccos(np.clip(abs(float(hc["gh"] @ ct["gh"])), 0, 1)))), 1),
                    hist_sign_agree=int(hc["sign"] == ct["sign"]))

    def others(row, s, D, truth):
        """Errors of the real-time method under the causal and device-history calibrations."""
        for nm, cx in (("causal", causal_ctx(s)), ("hist", HI)):
            row["err_" + nm] = ""; row["hd_resid_" + nm] = ""; row["pre_corr_" + nm] = ""
            if nm == "causal":
                row["causal_corr"] = "" if cx is None else round(cx.cal["corr"], 3)
                row["causal_r2"] = "" if cx is None or cx.cal["r2"] != cx.cal["r2"] else round(cx.cal["r2"], 3)
            if cx is None:
                continue
            res = cx.dr(s, D, ["gyro+obd"])
            if res is None:
                continue
            p = res[0]["gyro+obd"]
            row["err_" + nm] = round(float(np.hypot(p[0] - truth[0], p[1] - truth[1])), 2)
            row["hd_resid_" + nm] = res[2]["hd_fit_resid_deg"]; row["pre_corr_" + nm] = res[2]["pre_corr"]

    def trip_errs(row, res, truth, modes):
        for md in modes:
            row["err_" + md] = round(float(np.hypot(res[0][md][0] - truth[0], res[0][md][1] - truth[1])), 2)
        p = res[0]["gyro+obd"]
        row["err_e"] = round(float(p[0] - truth[0]), 2); row["err_n"] = round(float(p[1] - truth[1]), 2)

    # ---------------- masked windows ----------------
    wins = []
    s = tg[0] + 35.0
    while s + DURS[0] <= tg[-1]:
        a = TR.ref(s)
        if a and a[2] >= 10:
            for D in DURS:
                b = TR.ref(s + D)
                if not b:
                    continue
                res = TR.dr(s, D, TRIP_MODES, full=True)
                if not res or res[1] < 100:
                    continue
                row = dict(duration_s=D, start_s=round(float(s), 1), t_to_end_s=round(float(tg[-1] - s - D), 1),
                           start_speed_kmh=round(float(a[2]), 1), dist_m=round(res[1], 1), nsat_start=int(a[4]), nsat_end=int(b[4]))
                row.update(res[2]); trip_errs(row, res, b, TRIP_MODES); others(row, s, D, b)
                wins.append(row)
        s += STEP

    # ---------------- real gaps and matched artificial gaps ----------------
    cum = np.concatenate([[0], np.cumsum(dtf > 3.0)])

    def start_for(L):
        """Start rule shared by real and artificial gaps: 10 s before the last fix, stepped back to a moving fix."""
        s = L - 10.0; tries = 0
        while tries < 11:
            r = TR.ref(s)
            if r and r[2] >= 10:
                return s, tries, r[2]
            s -= 5.0; tries += 1
        return None

    def gap_eval(L, j_end, gap_len, kind, gid, st):
        s = st[0]
        if s - 35 < tg[0]:
            return None
        D = float(tg[j_end] - s)
        res = TR.dr(s, D, ["hold", "gyro+obd", "gyro+obd_interp"], full=True)
        if not res:
            return None
        a0 = TR.ref(s); truth = (R.Ee[j_end], R.Nn[j_end])
        iL = int(np.searchsorted(tg, L + 1e-6)) - 1                       # last fix at or before L
        p30 = (tg >= L - 30) & (tg <= L + 1e-6); p10 = np.where((tg >= L - 10) & (tg <= L + 1e-6))[0]
        sres = ""
        if p30.sum() >= 5:
            sres = round(float(np.sqrt(np.mean((sog[p30] - TR.vo_fix[p30] * ct["sc"]) ** 2))), 2)
        inc = ""
        if len(p10) >= 4:
            i0, i1 = p10[:-1], p10[1:]; dts = tg[i1] - tg[i0]
            vm = (sog[i0] + sog[i1]) / 7.2; cm = R.c[i0] + wrap(R.c[i1] - R.c[i0]) / 2
            inc = round(float(np.median(np.hypot(R.Ee[i1] - R.Ee[i0] - vm * dts * np.sin(cm), R.Nn[i1] - R.Nn[i0] - vm * dts * np.cos(cm)))), 2)
        row = dict(kind=kind, gap_id=gid, gap_s=round(float(gap_len), 1), duration_s=round(D, 1), start_s=round(float(s), 1), back_steps=st[1],
                   t_to_end_s=round(float(tg[-1] - tg[j_end]), 1), start_speed_kmh=round(float(a0[2]), 1), nsat_start=int(a0[4]),
                   nsat_before=int(nsat[max(iL, 0)]), nsat_min30=int(nsat[p30].min()) if p30.any() else "", nsat_after=int(nsat[j_end]),
                   pre_fix_n30=int(p30.sum()), pre_speed_resid_kmh=sres, pre_pos_incons_m=inc,
                   imu_gap_in_gap_s=round(max_dt(R.tA, L, tg[j_end]), 2), obd_gap_in_gap_s=round(max_dt(TR.St, L, tg[j_end]), 2))
        row.update(res[2]); trip_errs(row, res, truth, ["hold", "gyro+obd", "gyro+obd_interp"]); others(row, s, D, truth)
        return row

    rng = random.Random(seed)
    gaps = []; n_pl = 0
    real_idx = np.where((dtf > 10) & (dtf <= 180))[0]
    for gi, i in enumerate(real_idx):
        st = start_for(float(tg[i]))
        if st is None:
            continue
        row = gap_eval(float(tg[i]), int(i + 1), float(dtf[i]), "real", gi, st)
        if row is None:
            continue
        gaps.append(row)
        glen = float(dtf[i])
        lo = np.searchsorted(tg, tg[0] + glen + 115.0)
        cand = list(range(int(lo), n - 1)); rng.shuffle(cand)
        ok_c = []
        for j in cand[:250]:
            a_i = max(int(np.searchsorted(tg, tg[j] - glen - 80.0)) - 1, 0)
            b_i = min(int(np.searchsorted(tg, tg[j] + 10.0)), n - 1)
            if cum[b_i] - cum[a_i] != 0:                                   # positioning must be continuous around the artificial gap
                continue
            sp = start_for(float(tg[j] - glen))
            if sp is None or sp[1] != st[1]:                               # same number of back-steps, hence the same DR duration
                continue
            ok_c.append((abs(sp[2] - st[2]), j, sp))
        ok_c.sort(key=lambda t: t[0])                                      # closest start speed first
        got = 0; used = []
        for _, j, sp in ok_c:
            if any(abs(tg[j] - tg[u]) < 20 for u in used):                 # keep artificial gaps apart
                continue
            pr = gap_eval(float(tg[j] - glen), int(j), glen, "placebo", gi, sp)
            if pr is None:
                continue
            gaps.append(pr); got += 1; n_pl += 1; used.append(j)
            if got >= NPLACEBO:
                break

    info.update(gps_fixes=n, gps_span_s=round(float(tg[-1] - tg[0]), 0), n_windows=len(wins),
                n_gaps=sum(1 for g in gaps if g["kind"] == "real"), n_placebo=n_pl)
    return info, wins, gaps, ct


FE = ["dr_dist_m", "net_turn_deg", "abs_turn_deg", "stop_frac", "hd_fit_resid_deg", "pre_corr", "gyro_bias_dps_win", "obd_scale_win",
      "imu_max_dt_s", "obd_max_dt_s", "Jpsi_e", "Jpsi_n", "Jb_e", "Jb_n", "Js_e", "Js_n"]
OT = ["err_e", "err_n", "err_causal", "hd_resid_causal", "pre_corr_causal", "causal_corr", "causal_r2", "err_hist", "hd_resid_hist", "pre_corr_hist"]
TAG = ["driver", "device", "date", "trip", "gate_pass", "gyro_gps_corr", "accel_fit_r2", "obd_interval_s",
       "hist_n", "hist_age_days", "hist_corr_med", "hist_r2_med", "hist_gate_rate", "hist_tilt_diff_deg", "hist_sign_agree"]
TF = ["driver", "device", "date", "trip", "status", "gps_fixes", "gps_span_s", "imu_hz", "tilt_deg", "gyro_gps_corr", "gps_lag_s", "sign_flipped",
      "obd_interval_s", "obd_lag_s", "obd_scale", "accel_fit_r2", "gate_pass", "hist_n", "hist_age_days", "hist_corr_med", "hist_r2_med",
      "hist_gate_rate", "hist_tilt_diff_deg", "hist_sign_agree", "n_windows", "n_gaps", "n_placebo"]
WF = TAG + ["duration_s", "start_s", "t_to_end_s", "start_speed_kmh", "dist_m", "nsat_start", "nsat_end"] + FE + ["err_" + m for m in TRIP_MODES] + OT
GF = (TAG + ["kind", "gap_id", "gap_s", "duration_s", "start_s", "back_steps", "t_to_end_s", "start_speed_kmh", "nsat_start", "nsat_before", "nsat_min30", "nsat_after",
             "pre_fix_n30", "pre_speed_resid_kmh", "pre_pos_incons_m", "imu_gap_in_gap_s", "obd_gap_in_gap_s"] + FE
      + ["err_hold", "err_gyro+obd", "err_gyro+obd_interp"] + OT)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--trips", default=os.path.join(here, "gyro_cohort_trips.csv"))
    ap.add_argument("--per-driver", type=int, default=300, help="trips per participant (random, then processed in date order); 0 = every trip")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--min-gps-kb", type=float, default=30.0)
    ap.add_argument("--suffix", default="_v3b")
    a = ap.parse_args()
    if not os.path.isfile(a.trips):
        sys.exit("Trip list not found: " + a.trips)
    by = defaultdict(list)
    with open(a.trips, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["driver"]].append(r)
    # a trip stored under several participant folders belongs to the participant with the most trips
    print("checking for trips stored under more than one participant ...", flush=True)
    owner = {}; size = {}; ntot = {d: len(v) for d, v in by.items()}
    for d in by:
        for r in by[d]:
            try:
                sz = os.path.getsize(r["gps_file"])
            except OSError:
                sz = -1
            size[r["gps_file"]] = sz
            k = (r["date"], os.path.basename(r["acc_file"]).split("_")[0], sz)
            if sz >= 0 and (k not in owner or ntot[d] > ntot[owner[k]]):
                owner[k] = d
    shared = defaultdict(int)
    for d in by:
        keep = []
        for r in by[d]:
            k = (r["date"], os.path.basename(r["acc_file"]).split("_")[0], size[r["gps_file"]])
            if size[r["gps_file"]] >= 0 and owner.get(k) != d:
                shared[(d, owner[k])] += 1
            else:
                keep.append(r)
        by[d] = keep
    for (d, o), c in sorted(shared.items(), key=lambda t: -t[1]):
        if c >= 5:
            print("    %d trips of %s are also stored under %s and are counted there" % (c, d, o))
    ndup_pre = sum(shared.values())
    rng = random.Random(a.seed)
    ft = open(os.path.join(here, "outage_trips" + a.suffix + ".csv"), "w", newline="", encoding="utf-8")
    fw = open(os.path.join(here, "outage_windows" + a.suffix + ".csv"), "w", newline="", encoding="utf-8")
    fg = open(os.path.join(here, "outage_gaps" + a.suffix + ".csv"), "w", newline="", encoding="utf-8")
    wt = csv.DictWriter(ft, TF, extrasaction="ignore"); ww = csv.DictWriter(fw, WF, extrasaction="ignore", restval="")
    wg = csv.DictWriter(fg, GF, extrasaction="ignore", restval="")
    wt.writeheader(); ww.writeheader(); wg.writeheader()
    seen = set(); S = defaultdict(list); t0 = time.time(); done = 0; ndup = 0

    def tkey(r):
        return (r["date"], os.path.basename(r["acc_file"]).split("_")[0])

    for d in sorted(by):
        cand = by[d][:]; rng.shuffle(cand)
        pick = []
        for r in cand:
            if a.per_driver and len(pick) >= int(a.per_driver * 1.1) + 2:
                break
            sz = size.get(r["gps_file"], -1)
            if sz < a.min_gps_kb * 1024:
                continue
            k = tkey(r) + (sz,)
            if k in seen:                                   # same trip stored under another participant
                ndup += 1; wt.writerow(dict(driver=d, date=r["date"], trip=tkey(r)[1], status="duplicate_of_other_participant")); continue
            seen.add(k); pick.append(r)
        pick.sort(key=tkey)
        hist = defaultdict(lambda: deque(maxlen=5)); ghist = defaultdict(lambda: deque(maxlen=10)); ok = 0
        for r in pick:
            if a.per_driver and ok >= a.per_driver:
                break
            trip = tkey(r)[1]
            dev_raw = os.path.basename(os.path.dirname(os.path.dirname(r["acc_file"])))
            dev = "%06x" % (zlib.crc32(dev_raw.encode("utf-8")) & 0xFFFFFF)
            try:
                dord = date(2000 + int(r["date"][0:2]), int(r["date"][2:4]), int(r["date"][4:6])).toordinal()
            except ValueError:
                dord = 0
            H = hist[dev]; GH = ghist[dev]
            hinfo = dict(hist_n=len(H))
            if GH:
                hinfo.update(hist_corr_med=round(float(np.median([x[0] for x in GH])), 3),
                             hist_r2_med=round(float(np.nanmedian([x[1] for x in GH])), 3) if any(x[1] == x[1] for x in GH) else "",
                             hist_gate_rate=round(float(np.mean([x[2] for x in GH])), 2), hist_age_days=dord - GH[-1][3])
            try:
                R = load_trip(r["acc_file"], r["obd_file"], r["gps_file"])
                if isinstance(R, str):
                    info, wins, gaps, ct = dict(status=R), [], [], None
                else:
                    info, wins, gaps, ct = process_trip(R, hist_cal(H, R), zlib.crc32((d + r["date"] + trip).encode()))
            except Exception as ex:                                   # keep going on a bad file
                info, wins, gaps, ct = dict(status="error: " + type(ex).__name__ + " " + str(ex)[:80]), [], [], None
            info.update(driver=d, device=dev, date=r["date"], trip=trip); info.update(hinfo); wt.writerow(info); ft.flush()
            if info["status"] != "ok":
                continue
            GH.append((ct["corr"], ct["r2"], info["gate_pass"], dord))
            if ct["corr"] >= 0.5 and ct["r2"] == ct["r2"]:
                H.append(ct)
            if not wins:
                continue
            ok += 1; done += 1
            tag = {k: info.get(k, "") for k in TAG}
            for x in wins:
                x.update(tag); ww.writerow(x)
                S[("win", x["duration_s"])].append((x["err_gyro+obd"], x["err_causal"], x["err_hist"]))
            for x in gaps:
                x.update(tag); wg.writerow(x)
                S[("gap", x["kind"])].append((x["err_gyro+obd"], x["err_causal"], x["err_hist"]))
            fw.flush(); fg.flush()
        print("participant %-10s trips used %4d   total %5d   %.0f s" % (d, ok, done, time.time() - t0), flush=True)
    ft.close(); fw.close(); fg.close()

    def med(v, k):
        x = [t[k] for t in v if t[k] != ""]
        return (np.median(x), len(x)) if x else (float("nan"), 0)

    print("\nTrips stored under more than one participant (counted once): %d" % (ndup + ndup_pre))
    print("\n==== real-time method, median error (m) under the three calibrations [n] ====")
    print("%-22s %16s %16s %16s" % ("", "whole trip", "before outage", "earlier trips"))
    for key in [("win", D) for D in DURS] + [("gap", "real"), ("gap", "placebo")]:
        v = S.get(key, [])
        if v:
            print("%-22s " % ("masked %d s" % key[1] if key[0] == "win" else key[1] + " gaps") +
                  " ".join("%8.1f [%6d]" % med(v, k) for k in range(3)))
    print("\nWrote outage_trips%s.csv, outage_windows%s.csv, outage_gaps%s.csv in %s" % (a.suffix, a.suffix, a.suffix, here))


if __name__ == "__main__":
    main()
