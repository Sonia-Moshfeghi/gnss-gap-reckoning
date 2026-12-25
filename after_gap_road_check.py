r"""
after_gap_road_check.py - are the fixes that follow a natural gap further from the road than ordinary fixes?

For every natural gap (10-180 s without a fix, vehicle moving) the script measures the distance from the fixes to the
nearest OpenStreetMap road centreline:
    first fix after the gap, fixes 1-3 s and 3-10 s after it, the fixes in the 10 s before the gap,
    and control fixes: up to 4 instants of the same trip with continuous positioning and the closest speed.
A reference that is biased after reacquisition would show as a larger road distance after gaps than at controls,
fading with time since reacquisition.

Privacy: as in reference_quality.py. No coordinate leaves this computer; only fixed map squares inside --box are
requested from the OpenStreetMap Overpass service (squares already in osm_cache\ are reused). Outputs hold distances
and counts only.

Run in the folder that holds reference_quality.py, gyro_cohort_trips.csv and osm_cache\ :
    python after_gap_road_check.py
    python after_gap_road_check.py --per-driver 20      quick test

Writes after_gap_road_summary.txt (paste this back) and after_gap_road_by_gap.csv.
"""
import argparse, csv, os, random, sys, time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_quality import load_gps, RoadIndex, TILE, PAD, ROADS, ENDPOINTS   # noqa: E402
import json, urllib.parse, urllib.request

LOG = []
MINP = 20
ROLES = ["before", "first", "a1_3", "a3_10", "ctrl", "ctrl_a3_10"]


def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.append(s)


FAILED = []
NET = dict(bad=0, off=False)        # consecutive failed requests; off = stop asking the server


def one_square(s, w, size, cache):
    """Road data for one square from the cache or the server; None when the server gives no usable answer."""
    fn = os.path.join(cache, "roads_%.4f_%.4f_%.4f.json" % (s, w, size))
    names = [fn] + ([os.path.join(cache, "roads_%.2f_%.2f.json" % (s, w))] if abs(size - TILE) < 1e-9 else [])
    for c_ in names:
        if os.path.isfile(c_) and os.path.getsize(c_) > 20:
            try:
                with open(c_, "r", encoding="utf-8") as f:
                    js = json.load(f)
                if "error" not in str(js.get("remark", "")):
                    return js
            except ValueError:
                pass
    if NET["off"]:
        FAILED.append((s, w, size, "not requested (server was not answering)")); return None
    qy = '[out:json][timeout:180][maxsize:1073741824];way["highway"~"%s"](%.4f,%.4f,%.4f,%.4f);out tags geom;' % (
        ROADS, s - PAD, w - PAD, s + size + PAD, w + size + PAD)
    data = urllib.parse.urlencode({"data": qy}).encode(); last = ""
    for attempt in range(2):
        url = ENDPOINTS[(attempt + int(round(s * 1000 + w * 1000))) % len(ENDPOINTS)]
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "reference-quality-check/1.1"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read().decode("utf-8", "replace")
            try:
                js = json.loads(body)
            except ValueError:
                import re
                txt = " ".join(re.sub(r"<[^>]+>", " ", body).split())
                last = "server answered: " + txt[-220:]; NET["bad"] += 1
                time.sleep(60 if ("rate" in txt.lower() or "too many" in txt.lower() or "busy" in txt.lower()) else 20); continue
            if "error" in str(js.get("remark", "")):
                last = "server remark: " + str(js["remark"])[:160]; time.sleep(10); continue
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(js, f)
            time.sleep(3); NET["bad"] = 0
            return js
        except Exception as ex:
            last = type(ex).__name__ + " " + str(ex)[:120]; NET["bad"] += 1; time.sleep(20)
    if NET["bad"] >= 8 and not NET["off"]:
        NET["off"] = True
        say("    The map server is not answering (last reply: %s)." % last)
        say("    Continuing with the squares already in osm_cache. Run the script again later to fill in the rest; nothing downloaded so far is lost.")
    FAILED.append((s, w, size, last))
    return None


def pieces(s, w, size, cache):
    """Squares (s, w, size, data) that cover the tile; a square the server refuses is split in four, down to TILE/16.
    Parts that still fail are left out, and the rest of the tile is used."""
    js = one_square(s, w, size, cache)
    if js is not None:
        return [(s, w, size, js)]
    if size > TILE / 16 + 1e-9:
        FAILED.pop()
        out = []
        for i in (0, 1):
            for j in (0, 1):
                out += pieces(s + i * size / 2, w + j * size / 2, size / 2, cache)
        return out
    if not NET["off"]:
        say("    no road data for square %.4f,%.4f (size %.4f): %s" % (s, w, size, FAILED[-1][3]))
    return []


def q(v, p):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(np.percentile(v, p)) if len(v) else float("nan")


def boot(d, grp, fn, n=2000, seed=0):
    """Percentile interval of fn(values) when participants are resampled."""
    rng = np.random.default_rng(seed); u = np.unique(grp); idx = [np.flatnonzero(grp == g) for g in u]; out = []
    for _ in range(n):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))]); out.append(fn(d[pick]))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--trips", default=os.path.join(here, "gyro_cohort_trips.csv"))
    ap.add_argument("--per-driver", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--box", default="25.0,-81.0,27.5,-79.75", help="south,west,north,east of the road-data rectangle")
    ap.add_argument("--min-speed", type=float, default=20.0, help="km/h; fixes slower than this are not compared with the map")
    a = ap.parse_args()
    S0, W0, N0, E0 = [float(v) for v in a.box.split(",")]
    by = defaultdict(list)
    with open(a.trips, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["driver"]].append(r)
    rng = random.Random(a.seed); nrng = np.random.default_rng(a.seed)
    owner = {}; ntot = {d: len(v) for d, v in by.items()}          # a trip stored under several folders is read once
    for d in by:
        for r in by[d]:
            k = (r["date"], os.path.basename(r["gps_file"]))
            if k not in owner or ntot[d] > ntot[owner[k]]:
                owner[k] = d
    for d in list(by):
        by[d] = [r for r in by[d] if owner[(r["date"], os.path.basename(r["gps_file"]))] == d]
    drivers = sorted(by); t0 = time.time(); ntrip = 0; seen = set()
    GAPS = []                              # dict per gap (no coordinates)
    PTS = defaultdict(list)                # tile -> (lat, lon, gap index, role index)   kept in memory only

    def add(gi, role, lat, lon, idx):
        for i in idx:
            if S0 < lat[i] < N0 and W0 < lon[i] < E0:
                PTS[(np.floor((lat[i] - S0) / TILE), np.floor((lon[i] - W0) / TILE))].append((lat[i], lon[i], gi, ROLES.index(role)))

    for di, d in enumerate(drivers):
        cand = by[d][:]; rng.shuffle(cand); used = 0; ng = 0
        for r in cand:
            if used >= a.per_driver:
                break
            try:
                sz = os.path.getsize(r["gps_file"])
            except OSError:
                continue
            key = (r["date"], os.path.basename(r["gps_file"]), sz)
            if sz < 30 * 1024 or key in seen:
                continue
            seen.add(key)
            try:
                g = load_gps(r["gps_file"])
            except Exception:
                g = None
            if g is None:
                continue
            t, lat, lon, sog, c, nsat = g; used += 1; ntrip += 1
            dt = np.diff(t); mv = sog >= a.min_speed
            gaps = [i for i in np.where((dt > 10) & (dt <= 180))[0] if sog[max(i - 1, 0)] >= 10 and i + 2 < len(t)]
            if not gaps:
                continue
            # instants with continuous positioning for 80 s before and 12 s after, moving: candidates for controls
            cont = np.flatnonzero(mv[:-1] & (dt < 3))
            cont = [j for j in cont if j > 5 and t[j] - t[0] > 80 and t[-1] - t[j] > 12
                    and (dt[np.searchsorted(t, t[j] - 80):np.searchsorted(t, t[j] + 12)] < 3).all()]
            cont = np.array(cont, int)
            for i in gaps:
                j1 = i + 1                                           # first fix after the gap
                if not mv[j1]:
                    continue
                gi = len(GAPS); ng += 1
                tt = t - t[j1]
                GAPS.append(dict(driver=d, gap_s=round(float(dt[i]), 1), nsat_before=float(nsat[i]), nsat_after=float(nsat[j1]),
                                 speed_after_kmh=round(float(sog[j1]), 1)))
                add(gi, "first", lat, lon, [j1])
                add(gi, "a1_3", lat, lon, np.flatnonzero((tt > 0.5) & (tt <= 3) & mv))
                add(gi, "a3_10", lat, lon, np.flatnonzero((tt > 3) & (tt <= 10) & mv))
                tb = t - t[i]
                add(gi, "before", lat, lon, np.flatnonzero((tb > -10) & (tb <= 0) & mv))
                if len(cont):
                    far = cont[np.abs(t[cont] - t[j1]) > 30 + dt[i]]
                    if len(far):
                        order = far[np.argsort(np.abs(sog[far] - sog[j1]) + nrng.uniform(0, 0.5, len(far)))]
                        chosen = []
                        for j in order:                              # up to 4 controls at least 20 s apart
                            if all(abs(t[j] - t[k]) > 20 for k in chosen):
                                chosen.append(j)
                            if len(chosen) == 4:
                                break
                        add(gi, "ctrl", lat, lon, chosen)
                        for j in chosen:
                            tc = t - t[j]; add(gi, "ctrl_a3_10", lat, lon, np.flatnonzero((tc > 3) & (tc <= 10) & mv))
        print("participant %-10s trips read %3d  gaps %4d   total trips %5d   %.0f s" % (d, used, ng, ntrip, time.time() - t0), flush=True)

    say("\ntrips read %d from %d participants; natural gaps with a moving first fix: %d" % (ntrip, len(drivers), len(GAPS)))
    if not GAPS:
        return
    cache = os.path.join(here, "osm_cache"); os.makedirs(cache, exist_ok=True)
    SUM = np.zeros((len(GAPS), len(ROLES))); CNT = np.zeros((len(GAPS), len(ROLES))); miss = 0
    tiles = sorted(PTS, key=lambda k: -len(PTS[k]))
    for n_, k in enumerate(tiles):
        s = S0 + k[0] * TILE; w = W0 + k[1] * TILE
        pts = np.array(PTS[k], float)
        pc = pieces(s, w, TILE, cache)
        have = np.zeros(len(pts), bool); els = []; ids = set()
        for ps, pw, psz, js in pc:
            have |= (pts[:, 0] >= ps) & (pts[:, 0] < ps + psz) & (pts[:, 1] >= pw) & (pts[:, 1] < pw + psz)
            for el in js.get("elements", []):
                if el.get("id") not in ids:
                    ids.add(el.get("id")); els.append(el)
        miss += int((~have).sum())
        if not have.any():
            continue
        dist = np.full(len(pts), np.nan)
        dist[have] = RoadIndex({"elements": els}, s + TILE / 2, w + TILE / 2).dist(pts[have, 0], pts[have, 1])
        ok = np.isfinite(dist)
        np.add.at(SUM, (pts[ok, 2].astype(int), pts[ok, 3].astype(int)), dist[ok]); np.add.at(CNT, (pts[ok, 2].astype(int), pts[ok, 3].astype(int)), 1)
        print("    tile %d of %d: %d fixes" % (n_ + 1, len(tiles), len(pts)), flush=True)
    PTS.clear()
    with np.errstate(invalid="ignore", divide="ignore"):
        D = SUM / CNT                                                 # mean road distance per gap and role (nan when absent)
    D = dict(zip(ROLES, D.T)); drv = np.array([g["driver"] for g in GAPS]); gap_s = np.array([g["gap_s"] for g in GAPS])
    nsa = np.array([g["nsat_after"] for g in GAPS])
    say("fixes compared with the map: %d; fixes in map squares that could not be downloaded: %d (%.1f%%)" % (int(CNT.sum()), miss, 100.0 * miss / max(1, miss + CNT.sum())))
    say("\n[road distance, m] mean per gap over the fixes of each kind; speed >= %.0f km/h" % a.min_speed)
    names = dict(before="10 s before the gap", first="first fix after the gap", a1_3="1-3 s after", a3_10="3-10 s after",
                 ctrl="control instants, same trip", ctrl_a3_10="3-10 s after control instants")
    for r_ in ROLES:
        v = D[r_]; n = np.isfinite(v).sum()
        say("    %-30s n=%5d  median %5.1f  75th %5.1f  90th %5.1f  95th %5.1f  | beyond 10 m %4.1f%%  beyond 20 m %4.1f%%"
            % (names[r_], n, q(v, 50), q(v, 75), q(v, 90), q(v, 95), 100 * np.nanmean(np.where(np.isfinite(v), v > 10, np.nan)),
               100 * np.nanmean(np.where(np.isfinite(v), v > 20, np.nan))))

    def paired(x, y, label, mask=None):
        ok = np.isfinite(D[x]) & np.isfinite(D[y])
        if mask is not None:
            ok &= mask
        if ok.sum() < MINP:
            say("    %-46s too few pairs (%d)" % (label, ok.sum())); return
        dd = D[x][ok] - D[y][ok]; lg = np.log1p(D[x][ok]) - np.log1p(D[y][ok]); g_ = drv[ok]
        lo, hi = boot(dd, g_, np.mean); l2, h2 = boot(lg, g_, lambda v: np.exp(np.mean(v))); l3, h3 = boot(dd, g_, np.median)
        say("    %-46s pairs %5d (%2d participants) | difference: mean %+5.2f m (95%% CI %+5.2f to %+5.2f), median %+5.2f m (%+5.2f to %+5.2f) | ratio of (1+d) %.2f (%.2f-%.2f) | first is larger in %.0f%%"
            % (label, ok.sum(), len(np.unique(g_)), dd.mean(), lo, hi, np.median(dd), l3, h3, np.exp(lg.mean()), l2, h2, 100 * (dd > 0).mean()))

    say("\n[paired comparisons] same gap; intervals by resampling participants")
    paired("first", "ctrl", "first fix after gap  vs  control instants")
    paired("first", "before", "first fix after gap  vs  10 s before gap")
    paired("a1_3", "ctrl", "1-3 s after gap  vs  control instants")
    paired("a3_10", "ctrl_a3_10", "3-10 s after gap  vs  3-10 s after controls")
    paired("first", "a3_10", "first fix after gap  vs  3-10 s after gap")
    paired("before", "ctrl", "10 s before gap  vs  control instants")
    say("\n[by gap length] first fix after gap vs control instants")
    for lo, hi in ((10, 12), (12, 29), (29, 39), (39, 180)):
        paired("first", "ctrl", "    gap length (%d, %d] s" % (lo, hi), (gap_s > lo) & (gap_s <= hi))
    say("\n[by satellites after the gap] first fix after gap vs control instants")
    paired("first", "ctrl", "    fewer than 8 satellites after", nsa < 8)
    paired("first", "ctrl", "    8 or more satellites after", nsa >= 8)

    with open(os.path.join(here, "after_gap_road_by_gap.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["driver", "gap_s", "nsat_before", "nsat_after", "speed_after_kmh"] + ["road_m_" + r_ for r_ in ROLES]
        w = csv.DictWriter(f, cols); w.writeheader()
        for i, g in enumerate(GAPS):
            row = dict(g)
            for r_ in ROLES:
                row["road_m_" + r_] = "" if not np.isfinite(D[r_][i]) else round(float(D[r_][i]), 2)
            w.writerow(row)
    with open(os.path.join(here, "after_gap_road_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    print("\nWrote after_gap_road_summary.txt and after_gap_road_by_gap.csv in", here)


if __name__ == "__main__":
    main()
