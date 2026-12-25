r"""
reference_quality.py - how good are the unit's own GPS fixes?  Three checks that need no extra hardware.

  1. Road map   : distance from moving fixes to the nearest OpenStreetMap road centreline (independent cross-track check).
  2. Stationary : scatter of fixes while the vehicle is stopped (receiver precision).
  3. After gaps : fix consistency in the 10 s after each natural gap, against the 10 s before and against ordinary driving.

Privacy: no coordinate leaves this computer. The script downloads public road data for one fixed rectangle
(--box, default South Florida) from the OpenStreetMap Overpass service; the request contains only that rectangle.
Fixes outside the rectangle are left out of check 1. Outputs hold distances and counts only.

Run in the folder holding gyro_cohort_trips.csv (numpy and scipy needed; internet needed once, for the road data):
    python reference_quality.py
    python reference_quality.py --per-driver 10        quick test
    python reference_quality.py --skip-map             checks 2 and 3 only (no download)

Writes reference_summary.txt (paste this back), reference_by_participant.csv, and the folder osm_cache\ (road data).
"""
import argparse, csv, json, os, random, sys, time, urllib.parse, urllib.request
from collections import defaultdict
from datetime import date
import numpy as np

R_E = 6371000.0
TILE = 0.25
PAD = 0.006
ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter"]
ROADS = "^(motorway|trunk|primary|secondary|tertiary)(_link)?$|^(unclassified|residential|living_street|service)$"
MAJOR = ("motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link")
LOG = []


def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.append(s)


def ts_epoch(s):
    d = date(int(s[0:4]), int(s[5:7]), int(s[8:10])).toordinal()
    tail = s[17:]; n = 0
    while n < len(tail) and (tail[n].isdigit() or tail[n] == "."):
        n += 1
    return d * 86400.0 + int(s[11:13]) * 3600 + int(s[14:16]) * 60 + float(tail[:n])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_gps(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
                u = r["utc"]; tu = int(u[0:2]) * 3600 + int(u[3:5]) * 60 + float(u[6:])
                c = float(r["cog"]); cdeg = np.floor(c) + (c - np.floor(c)) * 100.0 / 60.0
                lat = float(r["loc"]["lat"]); lon = float(r["loc"]["lon"])
                if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                    continue
                rows.append((tu, lat, lon, float(r["sog"]), cdeg, float(r.get("nsat", 0) or 0)))
            except (KeyError, TypeError, ValueError):
                continue
    if len(rows) < 60:
        return None
    g = np.array(rows, float)
    t = g[:, 0].copy(); t[1:] += 86400.0 * np.cumsum(np.diff(g[:, 0]) < -43200)      # midnight roll-over
    _, ui = np.unique(np.round(t, 2), return_index=True)
    return t[ui], g[ui, 1], g[ui, 2], g[ui, 3], np.radians(g[ui, 4]), g[ui, 5]


# ---------------------------------------------------------------- road data
def fetch_tile(s, w, cache, size=TILE):
    """Road data for one square; a square the server refuses (too large or busy) is fetched as four quarters."""
    fn = os.path.join(cache, "roads_%.4f_%.4f_%.4f.json" % (s, w, size))
    old = os.path.join(cache, "roads_%.2f_%.2f.json" % (s, w))
    for c_ in ((fn, old) if size == TILE else (fn,)):
        if os.path.isfile(c_) and os.path.getsize(c_) > 20:
            with open(c_, "r", encoding="utf-8") as f:
                return json.load(f)
    q = '[out:json][timeout:600][maxsize:2000000000];way["highway"~"%s"](%.4f,%.4f,%.4f,%.4f);out tags geom;' % (ROADS, s - PAD, w - PAD, s + size + PAD, w + size + PAD)
    data = urllib.parse.urlencode({"data": q}).encode()
    last = ""
    for attempt in range(3 if size > TILE / 4 else 6):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "reference-quality-check/1.0"})
            with urllib.request.urlopen(req, timeout=900) as r:
                js = json.loads(r.read().decode("utf-8"))
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(js, f)
            return js
        except Exception as ex:
            last = type(ex).__name__ + " " + str(ex)[:120]
            time.sleep(15 + 20 * attempt)
    if size > TILE / 4 + 1e-9:                                     # split into quarters and merge
        parts = [fetch_tile(s + i * size / 2, w + j * size / 2, cache, size / 2) for i in (0, 1) for j in (0, 1)]
        if all(p is not None for p in parts):
            seen = set(); els = []
            for p in parts:
                for el in p.get("elements", []):
                    if el.get("id") not in seen:
                        seen.add(el.get("id")); els.append(el)
            js = {"elements": els}
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(js, f)
            return js
    say("    could not download square %.3f,%.3f (size %.3f): %s" % (s, w, size, last))
    return None


class RoadIndex(object):
    """Road segments of one tile in local metres, with exact point-to-segment distance."""

    def __init__(self, js, lat0, lon0, classes=None):
        from scipy.spatial import cKDTree
        self.lat0 = lat0; self.lon0 = lon0; self.cl = np.cos(np.radians(lat0))
        A = []; B = []
        for el in js.get("elements", []):
            if el.get("type") != "way" or "geometry" not in el:
                continue
            hw = el.get("tags", {}).get("highway", "")
            if classes is not None and hw not in classes:
                continue
            la = np.array([p["lat"] for p in el["geometry"]], float); lo = np.array([p["lon"] for p in el["geometry"]], float)
            if len(la) < 2:
                continue
            x, y = self.xy(la, lo)
            A.append(np.c_[x[:-1], y[:-1]]); B.append(np.c_[x[1:], y[1:]])
        self.n = 0
        if not A:
            return
        self.A = np.concatenate(A); self.B = np.concatenate(B)
        L = np.hypot(*(self.B - self.A).T); k = np.maximum(1, np.ceil(L / 10.0).astype(int))        # sample points every <= 10 m
        seg = np.repeat(np.arange(len(L)), k + 1)
        f = np.concatenate([np.linspace(0, 1, kk + 1) for kk in k])
        P = self.A[seg] + f[:, None] * (self.B[seg] - self.A[seg])
        self.seg = seg; self.tree = cKDTree(P); self.n = len(L)

    def xy(self, lat, lon):
        return np.radians(np.asarray(lon) - self.lon0) * self.cl * R_E, np.radians(np.asarray(lat) - self.lat0) * R_E

    def dist(self, lat, lon):
        x, y = self.xy(lat, lon); Q = np.c_[x, y]
        if self.n == 0:
            return np.full(len(Q), np.nan)
        _, ii = self.tree.query(Q, k=min(6, len(self.seg)))
        if ii.ndim == 1:
            ii = ii[:, None]
        best = np.full(len(Q), np.inf)
        for j in range(ii.shape[1]):
            s_ = self.seg[ii[:, j]]; a = self.A[s_]; b = self.B[s_]; ab = b - a
            t = np.clip(((Q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            best = np.minimum(best, np.hypot(*(Q - (a + t[:, None] * ab)).T))
        return best


def q(v, p):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(np.percentile(v, p)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--trips", default=os.path.join(here, "gyro_cohort_trips.csv"))
    ap.add_argument("--per-driver", type=int, default=40)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--box", default="25.0,-81.0,27.5,-79.75", help="south,west,north,east of the road-data rectangle")
    ap.add_argument("--skip-map", action="store_true")
    a = ap.parse_args()
    S0, W0, N0, E0 = [float(v) for v in a.box.split(",")]
    by = defaultdict(list)
    with open(a.trips, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["driver"]].append(r)
    rng = random.Random(a.seed); nrng = np.random.default_rng(a.seed)
    MAP = defaultdict(list)            # tile -> (lat, lon, sog, driver index)
    STAT = []                          # (driver, duration, rms scatter, max excursion)
    GAPQ = []                          # (driver, gap_s, incons_before, incons_after, first_step_resid, nsat_before, nsat_after)
    CTRL = []                          # incons at random times of ordinary driving
    # a trip stored under several participant folders is read once, under the participant with the most trips
    owner = {}; ntot = {d: len(v) for d, v in by.items()}
    for d in by:
        for r in by[d]:
            k = (r["date"], os.path.basename(r["gps_file"]))
            if k not in owner or ntot[d] > ntot[owner[k]]:
                owner[k] = d
    for d in list(by):
        by[d] = [r for r in by[d] if owner[(r["date"], os.path.basename(r["gps_file"]))] == d]
    drivers = sorted(by); t0 = time.time(); ntrip = 0; seen = set()

    def incons(t, E, N, v, c, i0, i1):
        """median over consecutive fixes of |position step - speed x time along the course| (m)."""
        if i1 - i0 < 4:
            return np.nan
        a_, b_ = np.arange(i0, i1 - 1), np.arange(i0 + 1, i1); dt = t[b_] - t[a_]
        ok = (dt > 0.3) & (dt < 1.6)
        if ok.sum() < 3:
            return np.nan
        vm = (v[a_] + v[b_]) / 7.2; cm = c[a_] + wrap(c[b_] - c[a_]) / 2
        return float(np.median(np.hypot(E[b_] - E[a_] - vm * dt * np.sin(cm), N[b_] - N[a_] - vm * dt * np.cos(cm))[ok]))

    for di, d in enumerate(drivers):
        cand = by[d][:]; rng.shuffle(cand); used = 0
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
            la0 = np.radians(lat[0]); E = np.radians(lon - lon[0]) * np.cos(la0) * R_E; N = np.radians(lat - lat[0]) * R_E
            dt = np.diff(t)
            # 1. sample of moving fixes for the road map
            mv = np.where((sog > 20) & (nsat >= 4) & (lat > S0) & (lat < N0) & (lon > W0) & (lon < E0))[0][::5]
            for i in mv:
                MAP[(np.floor((lat[i] - S0) / TILE), np.floor((lon[i] - W0) / TILE))].append((lat[i], lon[i], sog[i], di))
            # 2. stationary periods of at least 30 s
            st = (sog < 1.0); st[1:] &= dt < 2.5
            edges = np.flatnonzero(np.diff(np.r_[0, st.astype(int), 0]))
            for b0, b1 in zip(edges[::2], edges[1::2]):
                if t[b1 - 1] - t[b0] >= 30 and b1 - b0 >= 20:
                    e_, n_ = E[b0:b1], N[b0:b1]
                    STAT.append((d, float(t[b1 - 1] - t[b0]), float(np.sqrt(e_.var() + n_.var())),
                                 float(np.hypot(e_ - np.median(e_), n_ - np.median(n_)).max())))
            # 3. fix consistency around natural gaps, and at random times
            for i in np.where((dt > 10) & (dt <= 180))[0]:
                b0 = int(np.searchsorted(t, t[i] - 10)); a1 = int(np.searchsorted(t, t[i + 1] + 10))
                if sog[max(i - 1, 0)] < 10 or i + 2 >= len(t):
                    continue
                first = np.nan
                if t[i + 2] - t[i + 1] < 1.6:
                    vm = (sog[i + 1] + sog[i + 2]) / 7.2; cm = c[i + 1] + wrap(c[i + 2] - c[i + 1]) / 2; d2 = t[i + 2] - t[i + 1]
                    first = float(np.hypot(E[i + 2] - E[i + 1] - vm * d2 * np.sin(cm), N[i + 2] - N[i + 1] - vm * d2 * np.cos(cm)))
                GAPQ.append((d, float(dt[i]), incons(t, E, N, sog, c, b0, i + 1), incons(t, E, N, sog, c, i + 1, a1), first,
                             float(nsat[i]), float(nsat[i + 1])))
            for i in nrng.integers(15, max(16, len(t) - 15), 3):
                if sog[i] >= 10 and (dt[max(i - 12, 0):i + 12] < 3).all():
                    CTRL.append((d, incons(t, E, N, sog, c, int(np.searchsorted(t, t[i] - 10)), i + 1),
                                 incons(t, E, N, sog, c, i + 1, int(np.searchsorted(t, t[i + 1] + 10)))))
        print("participant %-10s trips read %3d   total %5d   %.0f s" % (d, used, ntrip, time.time() - t0), flush=True)

    say("\ntrips read %d from %d participants" % (ntrip, len(drivers)))
    PP = defaultdict(dict)

    # ---------------- 2. stationary scatter
    say("\n[stationary] position scatter while stopped (>= 30 s); coordinates are stored on a 1.1 m grid, which alone gives about 0.5 m")
    if STAT:
        dur = np.array([s[1] for s in STAT]); rms = np.array([s[2] for s in STAT]); mx = np.array([s[3] for s in STAT])
        say("    periods %d | median length %.0f s | horizontal RMS scatter: median %.2f m, 90th pct %.2f m, 99th pct %.2f m"
            % (len(STAT), np.median(dur), np.median(rms), q(rms, 90), q(rms, 99)))
        say("    largest excursion within a period: median %.2f m, 90th pct %.2f m" % (np.median(mx), q(mx, 90)))
        for lo, hi in ((30, 60), (60, 180), (180, 1e9)):
            m = (dur >= lo) & (dur < hi)
            if m.sum():
                say("        length %3.0f-%-4s s: %6d periods  RMS median %.2f m  90th pct %.2f m" % (lo, "%.0f" % hi if hi < 1e8 else "up", m.sum(), np.median(rms[m]), q(rms[m], 90)))
        dd = np.array([s[0] for s in STAT])
        pm = [np.median(rms[dd == x]) for x in np.unique(dd)]
        say("    per participant (median RMS): median %.2f m, range %.2f to %.2f m" % (np.median(pm), min(pm), max(pm)))
        for x in np.unique(dd):
            PP[x]["stationary_rms_m"] = round(float(np.median(rms[dd == x])), 2); PP[x]["stationary_periods"] = int((dd == x).sum())

    # ---------------- 3. around natural gaps
    say("\n[after gaps] step consistency of fixes (m): |position step - speed x time along the course|, median over 10 s")
    if GAPQ:
        Gq = np.array([g[1:] for g in GAPQ], float)
        say("    natural gaps %d" % len(Gq))
        say("    10 s before gap: median %.2f, 90th pct %.2f | 10 s after gap: median %.2f, 90th pct %.2f"
            % (q(Gq[:, 1], 50), q(Gq[:, 1], 90), q(Gq[:, 2], 50), q(Gq[:, 2], 90)))
        ok = np.isfinite(Gq[:, 1]) & np.isfinite(Gq[:, 2])
        say("    paired (after - before): median %.2f m; after is worse in %.0f%% of %d gaps" % (np.median(Gq[ok, 2] - Gq[ok, 1]), 100 * (Gq[ok, 2] > Gq[ok, 1]).mean(), ok.sum()))
        say("    first step after reacquisition: median %.2f m, 90th pct %.2f m, 99th pct %.2f m" % (q(Gq[:, 3], 50), q(Gq[:, 3], 90), q(Gq[:, 3], 99)))
        say("    satellites: before median %.0f, after median %.0f; after < before in %.0f%% of gaps" % (np.median(Gq[:, 4]), np.median(Gq[:, 5]), 100 * (Gq[:, 5] < Gq[:, 4]).mean()))
    if CTRL:
        C = np.array([c_[1:] for c_ in CTRL], float)
        say("    ordinary driving (random times): 10 s before median %.2f, 90th pct %.2f | 10 s after median %.2f, 90th pct %.2f  (n=%d)"
            % (q(C[:, 0], 50), q(C[:, 0], 90), q(C[:, 1], 50), q(C[:, 1], 90), len(C)))

    # ---------------- 1. road map
    if not a.skip_map:
        try:
            import scipy  # noqa: F401
        except ImportError:
            say("\n[road map] scipy not installed - skipped"); a.skip_map = True
    if not a.skip_map:
        cache = os.path.join(here, "osm_cache"); os.makedirs(cache, exist_ok=True)
        tiles = sorted(MAP, key=lambda k: -len(MAP[k]))
        nfix = sum(len(v) for v in MAP.values())
        say("\n[road map] %d sampled moving fixes in %d tiles of %.2f deg inside the rectangle %s" % (nfix, len(tiles), TILE, a.box))
        Dall = []; Dmaj = []; Sp = []; Dr = []; miss = 0
        for n_, k in enumerate(tiles):
            s = S0 + k[0] * TILE; w = W0 + k[1] * TILE
            js = fetch_tile(s, w, cache)
            pts = np.array(MAP[k], float)
            if js is None:
                miss += len(pts); continue
            ri = RoadIndex(js, s + TILE / 2, w + TILE / 2); rm = RoadIndex(js, s + TILE / 2, w + TILE / 2, MAJOR)
            Dall.append(ri.dist(pts[:, 0], pts[:, 1])); Dmaj.append(rm.dist(pts[:, 0], pts[:, 1])); Sp.append(pts[:, 2]); Dr.append(pts[:, 3])
            print("    tile %d of %d: %d road segments, %d fixes" % (n_ + 1, len(tiles), ri.n, len(pts)), flush=True)
            time.sleep(2)
        if Dall:
            Dall = np.concatenate(Dall); Dmaj = np.concatenate(Dmaj); Sp = np.concatenate(Sp); Dr = np.concatenate(Dr).astype(int)
            say("    fixes matched %d (tiles that could not be downloaded held %d fixes)" % (len(Dall), miss))
            say("    distance to nearest drivable road centreline, speed > 20 km/h: median %.1f m, 75th pct %.1f m, 90th pct %.1f m, 95th pct %.1f m; within 5 m %.0f%%, within 10 m %.0f%%, within 20 m %.0f%%"
                % (q(Dall, 50), q(Dall, 75), q(Dall, 90), q(Dall, 95), 100 * np.nanmean(Dall <= 5), 100 * np.nanmean(Dall <= 10), 100 * np.nanmean(Dall <= 20)))
            for lo, hi in ((20, 50), (50, 80), (80, 1e9)):
                m = (Sp >= lo) & (Sp < hi)
                if m.sum():
                    say("        speed %3.0f-%-4s km/h: %7d fixes  median %.1f m  90th pct %.1f m" % (lo, "%.0f" % hi if hi < 1e8 else "up", m.sum(), q(Dall[m], 50), q(Dall[m], 90)))
            m = (Sp > 80) & (Dmaj <= Dall + 0.5)                     # fixes whose nearest road is a motorway, trunk or primary road
            if m.sum():
                say("    speed > 80 km/h where the nearest road is a motorway, trunk or primary road (each carriageway is mapped separately; lanes add several metres): median %.1f m, 90th pct %.1f m, within 10 m %.0f%% (n=%d)"
                    % (q(Dmaj[m], 50), q(Dmaj[m], 90), 100 * np.nanmean(Dmaj[m] <= 10), m.sum()))
            pm = []
            for i in np.unique(Dr):
                v = Dall[Dr == i]
                if len(v) >= 200:
                    pm.append(np.nanmedian(v)); PP[drivers[i]]["road_dist_median_m"] = round(float(np.nanmedian(v)), 2)
                    PP[drivers[i]]["road_dist_p90_m"] = round(q(v, 90), 2); PP[drivers[i]]["road_fixes"] = int(len(v))
            if pm:
                say("    per participant (median distance): median %.1f m, range %.1f to %.1f m (%d participants)" % (np.median(pm), min(pm), max(pm), len(pm)))
    with open(os.path.join(here, "reference_by_participant.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["driver", "stationary_periods", "stationary_rms_m", "road_fixes", "road_dist_median_m", "road_dist_p90_m"]
        w = csv.DictWriter(f, cols, restval=""); w.writeheader()
        for d in sorted(PP):
            row = dict(driver=d); row.update(PP[d]); w.writerow(row)
    with open(os.path.join(here, "reference_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    print("\nWrote reference_summary.txt and reference_by_participant.csv in", here)


if __name__ == "__main__":
    main()
