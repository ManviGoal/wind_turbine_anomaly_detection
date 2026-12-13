#!/usr/bin/env python3
"""
First look at the CARE To Compare data (Farm A by default).  Version 2.

Step 1 (summary of all datasets):
    py -m wind_turbine_anomaly.explore_care --root .\\data --farm A --out care_out

Step 2 (quick baseline on ONE fault dataset, with a figure):
    py -m wind_turbine_anomaly.explore_care --root .\\data --farm A --out care_out --nbm --event-id 0 --target sensor_13_avg

Selection rule (decide it BEFORE looking at plots): model a temperature sensor that belongs to the
component named in the fault description, e.g. generator bearing -> a generator bearing temperature.
Do not pick the sensor or dataset with the nicest-looking plot. Report every run you do.

What the baseline does:
  - fits a gradient-boosted model on the first 60% of normal training rows (status filter below)
  - sets an alarm threshold from the next 20% (calibration), threshold = 3 x residual std there
  - monitors everything after that (rest of the training year, then the prediction period)
  - reports false-alarm days before the labelled window, and the first alarm inside the window
It is a first baseline, not a result: one dataset, one sensor, one simple threshold.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def sniff_sep(path):
    with open(path, "r", errors="ignore") as f:
        head = f.readline()
    return ";" if head.count(";") > head.count(",") else ","


def read_csv(path, **kw):
    return pd.read_csv(path, sep=sniff_sep(path), **kw)


def show_tree(root, depth=2):
    print(f"\nFolder tree under {root} (depth {depth}):")
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if len(rel.parts) <= depth:
            print("  " + str(rel) + ("/" if p.is_dir() else ""))


def find_farm_dir(root, farm):
    pat = re.compile(rf"farm[ _-]*{farm}$", re.I)
    cands = [d for d in [root] + list(root.rglob("*")) if d.is_dir() and pat.search(d.name)]
    return cands[0] if cands else None


def find_col(cols, *needles, exclude=()):
    for c in cols:
        lc = c.lower()
        if all(n in lc for n in needles) and not any(e in lc for e in exclude):
            return c
    return None


def stem_key(p):
    return (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder where CARE_To_Compare.zip was unzipped")
    ap.add_argument("--farm", default="A")
    ap.add_argument("--out", default="care_out")
    ap.add_argument("--nbm", action="store_true", help="also fit a quick baseline and save a figure")
    ap.add_argument("--event-id", default=None, help="fault dataset to use (file name without .csv)")
    ap.add_argument("--target", default=None, help="sensor column to model, e.g. sensor_13_avg")
    ap.add_argument("--train-status", default="0,2", help="status_type_id values treated as normal for training")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    farm_dir = find_farm_dir(root, args.farm)
    if farm_dir is None:
        print(f"Could not find a folder for farm {args.farm}.")
        show_tree(root)
        sys.exit(1)
    print(f"Farm folder: {farm_dir}")

    csvs = [p for p in farm_dir.rglob("*.csv") if not re.search(r"event_info|feature_desc", p.name, re.I)]
    csvs.sort(key=stem_key)
    ev_path = next(iter(sorted(farm_dir.rglob("event_info*.csv"))), None)
    fd_path = next(iter(sorted(farm_dir.rglob("feature_desc*.csv"))), None)
    print(f"Dataset files: {len(csvs)} | event_info: {ev_path.name if ev_path else 'NOT FOUND'} | "
          f"feature description: {fd_path.name if fd_path else 'NOT FOUND'}")
    if not csvs:
        show_tree(root)
        sys.exit(1)

    # ---- event info ----
    events = None
    anom = None
    c_id = c_lab = None
    if ev_path:
        events = read_csv(ev_path)
        print("\nevent_info columns:", list(events.columns))
        c_id = find_col(events.columns, "event", "id", exclude=("start", "end")) or find_col(events.columns, "id")
        c_lab = find_col(events.columns, "label")
        c_s = find_col(events.columns, "start", exclude=("id",))
        c_e = find_col(events.columns, "end", exclude=("id",))
        if c_s and c_e:
            events["_s"] = pd.to_datetime(events[c_s], errors="coerce")
            events["_e"] = pd.to_datetime(events[c_e], errors="coerce")
            events["_days"] = (events["_e"] - events["_s"]).dt.total_seconds() / 86400
        if c_lab:
            print("event labels:\n", events[c_lab].value_counts().to_string())
            anom = events[events[c_lab].astype(str).str.lower().str.contains("anomal")]
        else:
            anom = events
        c_desc_ev = find_col(events.columns, "descr")
        if c_desc_ev and anom is not None:
            print("\nfault types:\n", anom[c_desc_ev].value_counts().to_string())
        if "_days" in events and anom is not None:
            print(f"\nlabelled anomaly window (days): median {anom['_days'].median():.1f}, "
                  f"min {anom['_days'].min():.1f}, max {anom['_days'].max():.1f}")

    # ---- per-dataset summary ----
    rows = []
    for p in csvs:
        df = read_csv(p)
        c_t = find_col(df.columns, "time")
        c_st = find_col(df.columns, "status")
        c_tt = find_col(df.columns, "train")
        avg = [c for c in df.columns if c.lower().endswith("_avg")]
        t = pd.to_datetime(df[c_t], errors="coerce") if c_t else None
        r = {"file": p.name, "rows": len(df), "n_columns": len(df.columns), "n_avg_features": len(avg)}
        if t is not None:
            r["start"], r["end"] = t.min(), t.max()
            r["span_days"] = (t.max() - t.min()).total_seconds() / 86400
            r["interval_min"] = t.sort_values().diff().dt.total_seconds().median() / 60
        if avg:
            r["pct_missing_avg"] = round(100 * df[avg].isna().mean().mean(), 2)
        if c_tt:
            for k, v in df[c_tt].value_counts().items():
                r[f"rows_{k}"] = int(v)
        if c_st:
            r["status_values"] = {int(k): int(v) for k, v in df[c_st].value_counts().sort_index().items()}
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "dataset_summary.csv", index=False)
    if events is not None:
        events.to_csv(out / "event_info_copy.csv", index=False)

    print("\n=== HEADLINE NUMBERS FOR THE SLIDE ===")
    print(f"Datasets analysed: {len(summ)}")
    if "interval_min" in summ:
        print(f"Sampling interval (minutes, median): {summ['interval_min'].median():.1f}")
    if "span_days" in summ:
        print(f"Dataset length (days): median {summ['span_days'].median():.0f}, "
              f"min {summ['span_days'].min():.0f}, max {summ['span_days'].max():.0f}")
    print(f"Saved {out / 'dataset_summary.csv'}")

    if not args.nbm:
        print("\nRe-run with --nbm (and --event-id / --target) to fit the quick baseline and save the figure.")
        return

    # ---- quick normal-behaviour baseline on one fault dataset ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError:
        print("Install first: pip install matplotlib scikit-learn")
        sys.exit(1)

    if anom is None or "_s" not in anom or anom.empty:
        print("Could not read anomaly windows from event_info.")
        sys.exit(1)
    if args.event_id is not None:
        ev = events[events[c_id].astype(str) == str(args.event_id)].iloc[0]
        stem = str(args.event_id)
    else:
        ev = anom.iloc[0]
        stem = str(ev[c_id]) if c_id else None
    ds = next((p for p in csvs if p.stem == stem), None)
    if ds is None:
        print(f"No dataset file matches event id {stem}. Use --event-id with a file name (without .csv).")
        sys.exit(1)
    fault_desc = str(ev.get("event_description", "n/a"))
    print(f"\nBaseline on dataset {ds.name}: '{fault_desc}', labelled window {ev['_s']} to {ev['_e']}")

    df = read_csv(ds)
    c_t, c_st, c_tt = find_col(df.columns, "time"), find_col(df.columns, "status"), find_col(df.columns, "train")
    df[c_t] = pd.to_datetime(df[c_t], errors="coerce")
    df = df.sort_values(c_t).reset_index(drop=True)
    avg = [c for c in df.columns if c.lower().endswith("_avg")]

    target = args.target
    if target is None and fd_path is not None:
        fd = read_csv(fd_path)
        c_name = find_col(fd.columns, "name") or fd.columns[0]
        c_desc = find_col(fd.columns, "desc")
        if c_desc:
            temp_rows = fd[fd[c_desc].astype(str).str.contains("temperature", case=False, na=False)].copy()
            comp = r"\b(?:bearing|gearbox|gear|generator|winding|windings|stator|oil|transformer|hydraulic|converter)\b"
            env = r"ambient|outdoor|outside|external|nacelle"
            fl = fault_desc.lower()
            kw = next((k for k in ("generator bearing", "gearbox", "transformer", "hydraulic", "generator", "converter")
                       if k in fl), None)
            descs = temp_rows[c_desc].astype(str)
            match_fault = (descs.str.contains(kw, case=False, regex=False) if kw
                           else pd.Series(False, index=descs.index))
            temp_rows["_rank"] = np.where(match_fault, 0,
                                 np.where(descs.str.contains(comp, case=False, regex=True), 1,
                                 np.where(descs.str.contains(env, case=False, regex=True), 3, 2)))
            temp_rows = temp_rows.sort_values("_rank", kind="stable")
            temp_rows["_col"] = [f"{n}_avg" if f"{n}_avg" in df.columns else n for n in temp_rows[c_name]]
            temp_rows = temp_rows[temp_rows["_col"].isin(avg)]
            if len(temp_rows):
                print(f"Temperature sensors, best match to '{fault_desc}' first (use --target to choose):")
                for _, r in temp_rows.iterrows():
                    print(f"   {r['_col']}: {r[c_desc]}")
                if kw and temp_rows["_rank"].iloc[0] == 0:
                    target = temp_rows["_col"].iloc[0]
                    print(f"Target chosen automatically: {target}")
                else:
                    print("\nNo temperature sensor clearly matches this fault type. Pick one from the list above "
                          "and re-run with --target <column>. (Hydraulic faults may need a pressure sensor.)")
                    sys.exit(0)
    if target is None or target not in df.columns:
        print("Could not pick a target sensor. Re-run with --target <column name>. Avg columns include:", avg[:15])
        sys.exit(1)

    feats = [c for c in avg if c != target]
    if c_tt:
        is_train = df[c_tt].astype(str).str.lower().eq("train")
    else:
        is_train = pd.Series(np.arange(len(df)) < int(0.6 * len(df)))
    ok_status = pd.Series(True, index=df.index)
    if c_st:
        keep = {int(x) for x in args.train_status.split(",") if x.strip()}
        ok_status = df[c_st].isin(keep)
    tr = df[is_train & ok_status & df[target].notna()]
    n_tr = len(tr)
    if n_tr < 3000:
        print(f"Only {n_tr} usable training rows; the baseline will be weak. Check --train-status.")
    i1, i2 = int(0.6 * n_tr), int(0.8 * n_tr)
    fit_part, cal_part = tr.iloc[:i1], tr.iloc[i1:i2]
    model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
    model.fit(fit_part[feats], fit_part[target])

    df["pred"] = model.predict(df[feats])
    df["resid"] = df[target] - df["pred"]
    cal_resid = df.loc[cal_part.index, "resid"]
    base_mae, base_std = cal_resid.abs().mean(), cal_resid.std()
    thr = 3 * base_std
    interval_min = df[c_t].diff().dt.total_seconds().median() / 60
    win = max(1, int(round(24 * 60 / interval_min)))
    df["resid_roll"] = df["resid"].rolling(win, min_periods=max(1, win // 4)).mean()

    cal_start, cal_end = cal_part[c_t].iloc[0], cal_part[c_t].iloc[-1]
    s, e = ev["_s"], ev["_e"]
    mon = df[df[c_t] > cal_end]
    pre_win = mon[mon[c_t] < s]
    in_win = mon[(mon[c_t] >= s) & (mon[c_t] <= e)]
    a_pre = pre_win[pre_win["resid_roll"].abs() > thr]
    a_in = in_win[in_win["resid_roll"].abs() > thr]
    days_pre = pre_win[c_t].dt.normalize().nunique()
    alarm_days_pre = a_pre[c_t].dt.normalize().nunique()
    drift_now = pre_win["resid"].tail(win * 30).mean()
    drift_cal = cal_resid.mean()

    print("\n=== BASELINE (a first look, not a result) ===")
    print(f"Target: {target} | fit rows: {len(fit_part)} | calibration rows: {len(cal_part)} "
          f"({cal_start.date()} to {cal_end.date()})")
    print(f"Calibration MAE: {base_mae:.3f} | residual std: {base_std:.3f} | alarm threshold (3 std): {thr:.3f}")
    print(f"Monitoring period before the labelled window: {days_pre} days; "
          f"days with a 1-day-rolling alarm: {alarm_days_pre}")
    print(f"Mean residual, calibration period: {drift_cal:.3f} | last 30 days before window: {drift_now:.3f} "
          f"({(drift_now - drift_cal) / base_std:+.2f} calibration std)")
    if len(a_in):
        frac = (a_in[c_t].iloc[0] - s).total_seconds() / (e - s).total_seconds()
        print(f"First alarm inside the labelled window: {a_in[c_t].iloc[0]} "
              f"({100 * frac:.0f}% of the way through the window)")
    else:
        print("No alarm inside the labelled window (the model or sensor may not reflect this fault).")
    print("Caveat: one dataset, one sensor, one simple threshold. CARE score not computed here.")

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(df[c_t], df["resid_roll"], color="#17695F", lw=1.2, label="Residual (1-day rolling mean)")
    ax.axhline(thr, color="#9A4F05", ls="--", lw=1)
    ax.axhline(-thr, color="#9A4F05", ls="--", lw=1, label="±3 calibration std")
    ax.axvspan(cal_start, cal_end, color="#14202E", alpha=0.08, label="Threshold calibration")
    ax.axvspan(s, e, color="#9A4F05", alpha=0.15, label="Labelled fault window")
    ax.set_title(f"Frozen baseline: residuals vs labelled fault (Farm {args.farm}, dataset {ds.stem}, {target})")
    ax.set_ylabel("Actual minus predicted")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"baseline_residuals_{ds.stem}_{target}.png", dpi=200)
    print(f"Saved {out / f'baseline_residuals_{ds.stem}_{target}.png'}")


if __name__ == "__main__":
    main()
