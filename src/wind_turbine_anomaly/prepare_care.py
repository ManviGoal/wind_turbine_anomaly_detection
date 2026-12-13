"""Prepare CARE To Compare (Farm A) for streaming replay.

Usage:
  python -m wind_turbine_anomaly.prepare_care --farm-dir "data/Wind Farm A" --farm A
  python -m wind_turbine_anomaly.prepare_care --farm-dir "data/Wind Farm B" --farm B

Writes, per dataset:  <out>/<id>.parquet   (sorted by time, Avg signals only)
and one:              <out>/manifest.csv   (event label/type/window, split sizes)
Nothing here uses fault labels as model input; labels live only in the manifest.
"""
import argparse, sys
from pathlib import Path
import pandas as pd

NORMAL_STATUS = {0, 2}   # CARE status ids: 0 normal, 2 idle (both usable as "normal")


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        head = f.readline()
    sep = max(",;\t|", key=head.count)       # delimiter = most frequent in the header line
    return pd.read_csv(p, sep=sep, low_memory=False)


def find(folder, *names):
    for n in names:
        hits = list(folder.rglob(n))
        if hits:
            return hits[0]
    return None


def col(df, *cands):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    raise KeyError(f"none of {cands} in {list(df.columns)[:12]}...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm-dir", required=True, type=Path)
    ap.add_argument("--farm", default="A", help="farm label: A, B or C")
    ap.add_argument("--out", default=None, type=Path, help="default: data/prepared/<farm>")
    a = ap.parse_args()
    a.out = a.out or Path("data/prepared") / a.farm
    a.out.mkdir(parents=True, exist_ok=True)

    ev_path = find(a.farm_dir, "event_info.csv")
    if ev_path is None:
        sys.exit("event_info.csv not found under --farm-dir")
    ev = read_csv(ev_path)
    ev.columns = [c.strip().lower() for c in ev.columns]
    ev_id = col(ev, "event_id")
    ev = ev.set_index(ev_id)

    ds_dir = next((p for p in a.farm_dir.rglob("datasets") if p.is_dir()), a.farm_dir)
    rows = []
    for p in sorted(ds_dir.glob("*.csv"), key=lambda x: int(x.stem) if x.stem.isdigit() else 10**9):
        if not p.stem.isdigit():
            continue
        df = read_csv(p)
        df.columns = [c.strip() for c in df.columns]
        tcol = col(df, "time_stamp", "timestamp", "time")
        df[tcol] = pd.to_datetime(df[tcol])
        df = df.sort_values(tcol).reset_index(drop=True)
        scol = col(df, "status_type_id", "status_type", "status")
        split = col(df, "train_test")
        feats = [c for c in df.columns if c.lower().endswith("_avg")]
        out = pd.DataFrame({
            "ts": df[tcol],
            "split": df[split].astype(str).str.lower(),      # train | prediction
            "status": df[scol].astype(int),
            "is_normal_op": df[scol].isin(NORMAL_STATUS),
        })
        out = pd.concat([out, df[feats].astype("float32")], axis=1)
        out.insert(0, "dataset_id", int(p.stem))
        out.insert(0, "farm", a.farm)
        try:
            out.to_parquet(a.out / f"{p.stem}.parquet", index=False)
        except ImportError:
            sys.exit("pip install pyarrow")

        e = ev.loc[int(p.stem)] if int(p.stem) in ev.index else None
        rows.append({
            "farm": a.farm,
            "dataset_id": int(p.stem),
            "asset_id": None if e is None else e.get("asset_id", e.get("asset")),
            "event_label": None if e is None else e.get("event_label"),
            "event_description": None if e is None else e.get("event_description"),
            "event_start": None if e is None else e.get("event_start"),
            "event_end": None if e is None else e.get("event_end"),
            "rows": len(out),
            "rows_train": int((out.split == "train").sum()),
            "rows_prediction": int((out.split != "train").sum()),
            "n_features": len(feats),
            "pct_nan_features": float(out[feats].isna().mean().mean() * 100),
        })
        print(f"{p.stem}: {len(out)} rows, {len(feats)} features")
    pd.DataFrame(rows).to_csv(a.out / "manifest.csv", index=False)
    print("manifest ->", a.out / "manifest.csv")


if __name__ == "__main__":
    main()
