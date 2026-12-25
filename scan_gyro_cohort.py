r"""
scan_gyro_cohort.py - which participants have GPS + OBD + accelerometer WITH gyroscope.

Layout assumed (same as audit_telematics.py):
    <data root>\<driver folder>\<device hash>\<YYMMDD>\<HHMMSS>_gps|_obd|_acc[.jsonl]

Run on the workstation:
    python scan_gyro_cohort.py
    python scan_gyro_cohort.py "<data root>" --all-acc --tol 180 --sample 5

Read-only. Writes two CSVs next to this script:
    gyro_cohort_drivers.csv   one row per participant
    gyro_cohort_trips.csv     one row per complete gyro trip (acc+gyro, OBD and GPS starting together)

How gyro is detected: the first record of an acc file is either
    {"@t": "acc.xyz", "x":..}                      -> accelerometer only
    {"@t": "acc.gyro_acc_xyz", "acc":.., "gyro":..} -> accelerometer + gyroscope
By default one acc file per day folder is opened (the stream type follows the device
firmware, so it does not change within a day). Use --all-acc to open every acc file.
"""
import argparse, csv, json, os, re, statistics, sys, time
from collections import defaultdict

KINDS = ("gps", "obd", "acc")
NAME = re.compile(r"^(\d{6})_(gps|obd|acc)(\.jsonl)?$", re.I)
DATE = re.compile(r"^\d{6}$")


def driver_id(folder):
    """'1010 1010 1010' -> '1010'; '1013 1014 1013 1014' -> '1013 1014'; non-numeric -> None."""
    parts = folder.split()
    if not parts or not all(p.isdigit() for p in parts):
        return None
    seen = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return " ".join(seen)


def secs(hhmmss):
    return int(hhmmss[:2]) * 3600 + int(hhmmss[2:4]) * 60 + int(hhmmss[4:6])


def first_record(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    return json.loads(line)
    except (OSError, ValueError):
        return None
    return None


def acc_kind(path):
    """'gyro', 'acc_only' or 'unreadable'."""
    r = first_record(path)
    if not isinstance(r, dict):
        return "unreadable"
    if "gyro" in r or "gyro" in str(r.get("@t", "")):
        return "gyro"
    return "acc_only"


def obd_speed_interval(path, max_lines=400):
    """Median seconds between obd.speed records in the first lines of the file (None if < 3)."""
    ts = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                if '"obd.speed"' not in line:
                    continue
                try:
                    t = json.loads(line)["@ts"]
                except (ValueError, KeyError):
                    continue
                h, m, s = t[11:].split(":")
                ts.append(int(h) * 3600 + int(m) * 60 + float(s))
    except OSError:
        return None
    if len(ts) < 3:
        return None
    return statistics.median(b - a for a, b in zip(ts, ts[1:]))


def nearest(start, others, tol):
    best = None
    for name, s in others:
        d = abs(s - start)
        if d <= tol and (best is None or d < best[1]):
            best = (name, d)
    return best[0] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--tol", type=int, default=180, help="max seconds between acc/obd/gps start times of one trip")
    ap.add_argument("--all-acc", action="store_true", help="open every acc file instead of one per day folder")
    ap.add_argument("--sample", type=int, default=5, help="complete gyro trips per driver whose OBD speed interval is measured")
    a = ap.parse_args()
    if not os.path.isdir(a.root):
        sys.exit("Root not found: " + a.root)

    D = defaultdict(lambda: dict(folders=set(), days=set(), n=dict(gps=0, obd=0, acc=0), days_all3=0,
                                 gyro_days=set(), acc_only_days=set(), unreadable=0,
                                 gyro_trips=0, complete=[]))
    skipped = []
    t0 = time.time()
    for folder in sorted(os.listdir(a.root)):
        top = os.path.join(a.root, folder)
        if not os.path.isdir(top):
            continue
        did = driver_id(folder)
        if did is None:
            skipped.append(folder)
            continue
        d = D[did]
        d["folders"].add(folder)
        print("scanning %-28s (%.0f s)" % (folder, time.time() - t0), flush=True)
        for dev in os.listdir(top):
            devp = os.path.join(top, dev)
            if not os.path.isdir(devp):
                continue
            for date in os.listdir(devp):
                dayp = os.path.join(devp, date)
                if not DATE.match(date) or not os.path.isdir(dayp):
                    continue
                files = dict(gps=[], obd=[], acc=[])
                try:
                    entries = list(os.scandir(dayp))
                except OSError:
                    continue
                for e in entries:
                    m = NAME.match(e.name)
                    if not m or not e.is_file():
                        continue
                    try:
                        if e.stat().st_size == 0:
                            continue
                    except OSError:
                        continue
                    files[m.group(2).lower()].append((e.name, secs(m.group(1))))
                if not any(files.values()):
                    continue
                d["days"].add(date)
                for k in KINDS:
                    d["n"][k] += len(files[k])
                if all(files[k] for k in KINDS):
                    d["days_all3"] += 1
                if not files["acc"]:
                    continue
                files["acc"].sort(key=lambda x: x[1])
                kinds = {}
                if a.all_acc:
                    for name, _ in files["acc"]:
                        kinds[name] = acc_kind(os.path.join(dayp, name))
                else:
                    k = "unreadable"
                    for name, _ in files["acc"]:          # first readable acc file decides the day
                        k = acc_kind(os.path.join(dayp, name))
                        if k != "unreadable":
                            break
                    kinds = {name: k for name, _ in files["acc"]}
                vals = set(kinds.values())
                if "gyro" in vals:
                    d["gyro_days"].add(date)
                elif "acc_only" in vals:
                    d["acc_only_days"].add(date)
                else:
                    d["unreadable"] += 1
                for name, s in files["acc"]:
                    if kinds[name] != "gyro":
                        continue
                    d["gyro_trips"] += 1
                    o = nearest(s, files["obd"], a.tol)
                    g = nearest(s, files["gps"], a.tol)
                    if o and g:
                        d["complete"].append((date, os.path.join(dayp, name), os.path.join(dayp, o), os.path.join(dayp, g)))

    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for did in sorted(D, key=lambda x: [int(p) for p in x.split()]):
        d = D[did]
        comp = sorted(d["complete"])
        iv = []
        if a.sample and comp:
            step = max(1, len(comp) // a.sample)
            for c in comp[::step][:a.sample]:
                v = obd_speed_interval(c[2])
                if v is not None:
                    iv.append(v)
        gd = sorted(d["gyro_days"])
        rows.append(dict(
            driver=did, folders=" | ".join(sorted(d["folders"])), days=len(d["days"]),
            gps_files=d["n"]["gps"], obd_files=d["n"]["obd"], acc_files=d["n"]["acc"],
            days_with_all3=d["days_all3"], acc_only_days=len(d["acc_only_days"]), gyro_days=len(gd),
            first_gyro_date=gd[0] if gd else "", last_gyro_date=gd[-1] if gd else "",
            gyro_trips=d["gyro_trips"], complete_gyro_trips=len(comp),
            obd_speed_interval_s=round(statistics.median(iv), 1) if iv else "",
            usable="yes" if comp else "no"))
    with open(os.path.join(here, "gyro_cohort_drivers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["driver"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(here, "gyro_cohort_trips.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["driver", "date", "acc_file", "obd_file", "gps_file"])
        for did in sorted(D):
            for c in sorted(D[did]["complete"]):
                w.writerow([did, c[0], c[1], c[2], c[3]])

    use = [r for r in rows if r["usable"] == "yes"]
    print("\n==== SUMMARY ====")
    print("participants scanned         :", len(rows))
    print("folders skipped (not IDs)    :", ", ".join(skipped) if skipped else "none")
    print("with GPS, OBD and acc files  :", sum(1 for r in rows if r["gps_files"] and r["obd_files"] and r["acc_files"]))
    print("with any gyro day            :", sum(1 for r in rows if r["gyro_days"]))
    print("USABLE (>=1 complete gyro trip):", len(use))
    print("complete gyro trips, total   :", sum(r["complete_gyro_trips"] for r in rows))
    fd = [r["first_gyro_date"] for r in rows if r["first_gyro_date"]]
    if fd:
        print("earliest gyro date (YYMMDD)  :", min(fd))
    fast = [r for r in use if r["obd_speed_interval_s"] != "" and r["obd_speed_interval_s"] <= 5]
    print("usable with OBD speed <= 5 s :", len(fast))
    print("\ndriver        gyro_days  complete_trips  first_gyro  obd_speed_s")
    for r in sorted(use, key=lambda r: -r["complete_gyro_trips"]):
        print("%-12s %9d %15d %11s %12s" % (r["driver"], r["gyro_days"], r["complete_gyro_trips"], r["first_gyro_date"], r["obd_speed_interval_s"]))
    print("\nWrote gyro_cohort_drivers.csv and gyro_cohort_trips.csv in", here)


if __name__ == "__main__":
    main()
