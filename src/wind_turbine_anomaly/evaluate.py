"""Event-level evaluation of a scores file (static baseline now; same script for later policies).

Alarm = score above threshold for `persist` consecutive 10-minute rows (36 = 6 h).
Fault dataset : detected if an alarm falls inside the labelled window; lead = window end - first alarm.
False alarm   : an alarm run that STARTS outside the labelled window (any run in a normal dataset).
Rate          : false alarms per 30.44 days of scored normal-operation stream (one turbine-month).
Reported separately for dev and test (see split.py). This is NOT the official CARE score.

  python evaluate.py --farm A --split data/splits/split.csv --label static
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ROWS_PER_DAY = 144
DOWNTIME_STATUS = 4
DOWNTIME_FILTER_DESCRIPTION = "status 4 excluded; status 3 service retained"


def exclude_downtime_rows(scores):
    return scores[scores.status != DOWNTIME_STATUS]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def evaluate_dataset(s, ev, persist):
    s = s.sort_values("row").reset_index(drop=True)
    above = (s.score > s.thr).astype(int)
    segments = s.row.diff().fillna(1).ne(1).cumsum()
    alarm = (
        above.groupby(segments)
        .transform(lambda run: run.rolling(persist, min_periods=persist).min())
        .fillna(0).astype(bool).to_numpy()
    )
    ts = pd.to_datetime(s.ts).reset_index(drop=True)
    starts = np.flatnonzero(alarm & ~np.r_[False, alarm[:-1]])
    r = {"rows_scored": len(s), "alarm_runs": len(starts)}
    fault = ev.event_label == "anomaly"
    if fault:
        es, ee = pd.to_datetime(ev.event_start), pd.to_datetime(ev.event_end)
        inw = ((ts >= es) & (ts <= ee)).to_numpy()
        det = bool((alarm & inw).any())
        first = ts[alarm & inw].min() if det else pd.NaT
        r.update(detected=det, coverage=float(alarm[inw].mean()) if inw.any() else np.nan,
                 lead_days=(ee - first).total_seconds() / 86400 if det else np.nan,
                 elapsed_frac=(first - es) / (ee - es) if det else np.nan,
                 window_rows=int(inw.sum()))
        r["false_alarms"] = int(sum(1 for i in starts if not inw[i] and ts[i] < es))
        r["normal_days"] = float(((ts < es).sum()) / ROWS_PER_DAY)
    else:
        r.update(
            detected=np.nan,
            lead_days=np.nan,
            elapsed_frac=np.nan,
            false_alarms=len(starts),
            normal_days=len(s) / ROWS_PER_DAY,
        )
    return r


def _summarise(d):
    f = d[d.event_label == "anomaly"]
    k, n = int(f.detected.sum()), len(f)
    lo, hi = wilson(k, n)
    days = d.normal_days.sum()
    lead = pd.to_numeric(f.lead_days, errors="coerce").dropna()
    elapsed = pd.to_numeric(f.elapsed_frac, errors="coerce").dropna()
    return {"datasets": len(d), "fault_events": n, "detected": k,
            "detection_rate": k / n if n else np.nan, "ci95_low": lo, "ci95_high": hi,
            "median_lead_days": lead.median() if not lead.empty else np.nan,
            "median_elapsed_frac": elapsed.median() if not elapsed.empty else np.nan,
            "false_alarms": int(d.false_alarms.sum()), "normal_days": round(days, 1),
            "fa_per_turbine_month": d.false_alarms.sum() / (days / 30.44) if days else np.nan,
            "downtime_exclusion": DOWNTIME_FILTER_DESCRIPTION}


def summarise(d):
    summary = _summarise(d)
    prefix = "without_downtime_"
    columns = [c for c in d.columns if c.startswith(prefix)]
    if columns:
        without_downtime = d[columns].rename(
            columns=lambda name: name[len(prefix):]
        )
        without_downtime["event_label"] = d.event_label
        summary.update({
            f"{prefix}{key}": value
            for key, value in _summarise(without_downtime).items()
        })
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default="A")
    ap.add_argument("--label", default="static")
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    ap.add_argument("--persist", type=int, default=36)
    a = ap.parse_args()
    res = Path("results") / a.farm
    sc = pd.read_csv(a.scores or res / f"scores_{a.label}.csv")
    man = pd.read_csv(a.manifest or Path("data/prepared") / a.farm / "manifest.csv")
    role = pd.read_csv(a.split)
    role = role[role.farm == a.farm].set_index("dataset_id").role
    rows = []
    for _, ev in man.iterrows():
        s = sc[(sc.dataset_id == ev.dataset_id) & (sc.split != "train")]
        if s.empty:
            continue
        r = evaluate_dataset(s, ev, a.persist)
        without_downtime = evaluate_dataset(exclude_downtime_rows(s), ev, a.persist)
        r.update({
            f"without_downtime_{key}": value
            for key, value in without_downtime.items()
        })
        rows.append({"dataset_id": int(ev.dataset_id), "asset_id": ev.asset_id, "role": role.get(ev.dataset_id, "test"),
                     "downtime_exclusion": DOWNTIME_FILTER_DESCRIPTION,
                     "event_label": ev.event_label, "event_description": ev.event_description, **r})
    d = pd.DataFrame(rows)
    d.to_csv(res / f"eval_{a.label}_per_dataset.csv", index=False)
    summ = {"all": summarise(d), **{ro: summarise(g) for ro, g in d.groupby("role")}}
    pd.DataFrame(summ).T.to_csv(res / f"eval_{a.label}_summary.csv")
    print(pd.DataFrame(summ).T.round(3).to_string())
    print("by fault type:\n", d[d.event_label == "anomaly"].assign(detected=lambda x: x.detected.astype(int)).groupby("event_description").detected.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
