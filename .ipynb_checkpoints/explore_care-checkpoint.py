#!/usr/bin/env python3
"""
First look at the CARE To Compare data (Farm A by default).

Run from a terminal after unzipping CARE_To_Compare.zip:

    pip install pandas numpy matplotlib scikit-learn
    python explore_care.py --root "C:/path/to/CARE_To_Compare" --farm A --out care_out
    python explore_care.py --root "C:/path/to/CARE_To_Compare" --farm A --out care_out --nbm

Step 1 (no --nbm) prints dataset facts and saves two small CSV files.
Step 2 (--nbm) also trains a quick normal-behaviour baseline on ONE fault dataset and saves a figure:
residuals against the labelled fault window. It is a first baseline for a progress slide, not a result.

Nothing here assumes exact file names: it searches for them and prints what it finds.
Paste the printed output back to Claude and attach care_out/baseline_residuals.png.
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
    ap.add_argument("--target", default=None, help="sensor column to model, e.g. sensor_11_avg")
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
        if "_days" in events:
            print(f"\nlabelled anomaly window (days): median {anom['_days'].median():.1f}, "
                  f"min {anom['_days'].min():.1f}, max {anom['_days'].max():.1f}")
    else:
        c_id = c_lab = None
        anom = None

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
            r["status_values"] = dict(df[c_st].value_counts().sort_index())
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
    if "n_avg_features" in summ:
        print(f"Avg features per dataset (median): {summ['n_avg_features'].median():.0f}")
    if "pct_missing_avg" in summ:
        print(f"Missing values in Avg columns (mean %): {summ['pct_missing_avg'].mean():.2f}")
    print(f"Saved {out / 'dataset_summary.csv'}")

    if not args.nbm:
        print("\nRe-run with --nbm to also fit the quick baseline and save the figure.")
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
        print("Could not read anomaly windows from event_info, so the baseline needs --event-id and a manual look.")
        sys.exit(1)
    if args.event_id is not None:
        ev = events[events[c_id].astype(str) == str(args.event_id)].iloc[0]
        stem = str(args.event_id)
    else:
        ev = anom.iloc[0]
        stem = str(ev[c_id]) if c_id else None
    ds = next((p for p in csvs if p.stem == stem), None)
    if ds is None:
        print(f"No dataset file matches event id {stem}. Files look like: {[p.name for p in csvs[:5]]}. "
              "Use --event-id with a file name (without .csv).")
        sys.exit(1)
    print(f"\nBaseline on dataset {ds.name}; labelled fault window {ev['_s']} to {ev['_e']}")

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
            comp = r"bearing|gearbox|gear|generator|winding|stator|oil|transformer|hydraulic|converter"
            env = r"ambient|outdoor|outside|external|nacelle"
            descs = temp_rows[c_desc].astype(str)
            temp_rows["_rank"] = np.where(descs.str.contains(comp, case=False), 0,
                                          np.where(descs.str.contains(env, case=False), 2, 1))
            temp_rows = temp_rows.sort_values("_rank", kind="stable")
            temp_rows["_col"] = [f"{n}_avg" if f"{n}_avg" in df.columns else n for n in temp_rows[c_name]]
            temp_rows = temp_rows[temp_rows["_col"].isin(avg)]
            if len(temp_rows):
                target = temp_rows["_col"].iloc[0]
                print(f"Target sensor chosen from feature description: {target} "
                      f"({temp_rows[c_desc].iloc[0]})")
                print("Other temperature candidates (use --target to switch):")
                for _, r in temp_rows.iloc[1:8].iterrows():
                    print(f"   {r['_col']}: {r[c_desc]}")
    if target is None:
        cand = [c for c in avg if "temp" in c.lower()]
        target = cand[0] if cand else None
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
    if len(tr) < 500:
        print(f"Only {len(tr)} usable training rows; the baseline will be weak. Check --train-status.")
    cut = int(0.8 * len(tr))
    fit_part, hold_part = tr.iloc[:cut], tr.iloc[cut:]
    model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
    model.fit(fit_part[feats], fit_part[target])

    df["pred"] = model.predict(df[feats])
    df["resid"] = df[target] - df["pred"]
    hold_resid = df.loc[hold_part.index, "resid"]
    base_mae, base_std = hold_resid.abs().mean(), hold_resid.std()
    interval_min = df[c_t].diff().dt.total_seconds().median() / 60
    win = max(1, int(round(24 * 60 / interval_min)))
    df["resid_roll"] = df["resid"].rolling(win, min_periods=max(1, win // 4)).mean()

    s, e = ev["_s"], ev["_e"]
    pre = df[(df[c_t] >= s - pd.Timedelta(days=7)) & (df[c_t] < s)]["resid"].abs().mean()
    before = df[(df[c_t] >= s - pd.Timedelta(days=14)) & (df[c_t] < s - pd.Timedelta(days=7))]["resid"].abs().mean()
    thr = 3 * base_std
    pred_part = df[(~is_train) & (df[c_t] < s)]
    cross = pred_part[pred_part["resid_roll"].abs() > thr]
    print("\n=== BASELINE (a first look, not a result) ===")
    print(f"Target sensor: {target} | training rows used: {len(fit_part)} | holdout rows: {len(hold_part)}")
    print(f"Holdout MAE: {base_mae:.3f} | holdout residual std: {base_std:.3f} | alarm threshold (3 std): {thr:.3f}")
    print(f"Mean |residual|, 14 to 7 days before fault window: {before:.3f}")
    print(f"Mean |residual|, 7 days before fault window:       {pre:.3f}")
    if len(cross):
        lead = (s - cross[c_t].iloc[0]).total_seconds() / 86400
        print(f"First 1-day rolling residual above threshold: {cross[c_t].iloc[0]} "
              f"({lead:.1f} days before the labelled window starts)")
    else:
        print("1-day rolling residual never crossed the 3-std threshold before the labelled window.")
    print("Caveat: one dataset, one sensor, one simple threshold. Use it only to show the pipeline idea works.")

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(df[c_t], df["resid_roll"], color="#17695F", lw=1.2, label="Residual (1-day rolling mean)")
    ax.axhline(thr, color="#9A4F05", ls="--", lw=1)
    ax.axhline(-thr, color="#9A4F05", ls="--", lw=1, label="±3 holdout std")
    ax.axvspan(s, e, color="#9A4F05", alpha=0.15, label="Labelled fault window")
    if (~is_train).any():
        ax.axvline(df.loc[~is_train, c_t].iloc[0], color="#14202E", lw=1, label="Training ends")
    ax.set_title(f"Baseline residuals vs labelled fault (Farm {args.farm}, dataset {ds.stem}, {target})")
    ax.set_ylabel("Actual minus predicted")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "baseline_residuals.png", dpi=200)
    print(f"Saved {out / 'baseline_residuals.png'}")


if __name__ == "__main__":
    main()
