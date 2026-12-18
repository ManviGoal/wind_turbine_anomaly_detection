"""Fit one FROZEN normal-behaviour baseline per dataset (static policy).

For each dataset: train rows in normal operation (status 0/2), first 60% -> fit,
next 10% -> calibration, and the remaining train rows -> monitored stream. One
gradient-boosting model per target temperature sensor
predicts it from the other signals. The anomaly score is the largest standardised
1-day rolling mean of residuals across targets. Threshold = max(k, mult x 99.9th pct of
the calibration score).

  python -m wind_turbine_anomaly.fit_baseline --farm A --farm-dir "data/Wind Farm A"
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from .nbm import pick_targets
from .scaling import is_near_constant, std_with_floor

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default="A")
    ap.add_argument("--farm-dir", type=Path)
    ap.add_argument("--prepared", type=Path)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--datasets", nargs="*", type=int, default=[])
    ap.add_argument("--targets", nargs="*", help="override target columns")
    ap.add_argument("--max-targets", type=int, default=8)
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--cal-frac", type=float, default=0.1)
    ap.add_argument("--subsample", type=int, default=3, help="use every n-th training row")
    ap.add_argument("--window", type=int, default=144, help="rolling window in rows (144 = 1 day)")
    ap.add_argument("--thr-mult", type=float, default=1.2)
    ap.add_argument("--k-floor", type=float, default=3.0)
    a = ap.parse_args()
    if not 0 < a.train_frac < 1 or not 0 < a.cal_frac < 1 or a.train_frac + a.cal_frac >= 1:
        raise SystemExit("--train-frac and --cal-frac must be positive and sum to less than 1")
    if a.subsample < 1 or a.window < 2 or a.max_targets < 1 or a.thr_mult <= 0 or a.k_floor <= 0:
        raise SystemExit("--subsample, --max-targets, --thr-mult and --k-floor must be positive; --window must be at least 2")
    prep = a.prepared or Path("data/prepared") / a.farm
    out = a.models or Path("models") / a.farm
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(prep.glob("*.parquet"), key=lambda p: int(p.stem))
    if a.datasets:
        files = [f for f in files if int(f.stem) in a.datasets]
    if not files:
        raise SystemExit(f"no prepared Parquet datasets found under {prep}")

    first = pd.read_parquet(files[0])
    avg = [c for c in first.columns if c.endswith("_avg")]
    if not avg:
        raise SystemExit(f"no average signal columns found in {files[0]}")
    if a.targets:
        targets = [(t, "given") for t in a.targets]
    else:
        targets = pick_targets(a.farm_dir, avg, a.max_targets)
    print("targets:", targets)
    json.dump({"targets": targets, "window": a.window}, open(out / "targets.json", "w"), indent=1)

    for f in files:
        df = pd.read_parquet(f)
        tr = df[(df.split == "train") & df.is_normal_op].reset_index(drop=True)
        cut = int(len(tr) * a.train_frac)
        cal_end = int(len(tr) * (a.train_frac + a.cal_frac))
        fit, cal = tr.iloc[:cut:a.subsample], tr.iloc[cut:cal_end]
        if fit.empty or cal.empty:
            raise ValueError(f"dataset {f.stem}: not enough normal training rows for fit/calibration")
        models, feats, mu, sd, rolls, residual_history = {}, {}, {}, {}, {}, {}
        fitted_targets = []
        for t, _ in targets:
            if is_near_constant(fit[t]):
                print(f"dataset {f.stem}: skipping near-constant target {t}", flush=True)
                continue
            X = [c for c in avg if c != t]
            ok = fit[t].notna()
            if not ok.any():
                continue
            m = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(fit.loc[ok, X], fit.loc[ok, t])
            res = (cal[t] - m.predict(cal[X])).reset_index(drop=True)
            r = res.rolling(a.window, min_periods=a.window // 2).mean()
            models[t], feats[t] = m, X
            mu[t] = float(r.mean())
            sd[t] = std_with_floor(r, fit[t])
            rolls[t] = (r - mu[t]).abs() / sd[t]
            residual_history[t] = res.tail(max(0, a.window - 1)).tolist()
            fitted_targets.append(t)
        if not fitted_targets or not any(r.notna().any() for r in rolls.values()):
            raise ValueError(f"dataset {f.stem}: no usable target residuals for calibration")
        cal_score = pd.DataFrame(rolls).max(axis=1).dropna()
        if cal_score.empty:
            raise ValueError(f"dataset {f.stem}: calibration produced no finite residual scores")
        thr = float(max(a.k_floor, a.thr_mult * cal_score.quantile(0.999)))
        input_mu = cal[avg].mean().fillna(0.0).astype(float).to_dict()
        input_sd = {
            feature: std_with_floor(cal[feature], fit[feature])
            for feature in avg
        }
        drift_features = [feature for feature in avg if not is_near_constant(fit[feature])]
        joblib.dump({
            "models": models, "feats": feats, "mu": mu, "sd": sd, "thr": thr,
            "targets": fitted_targets, "window": a.window,
            "features": avg, "drift_features": drift_features,
            "input_mu": input_mu, "input_sd": input_sd,
            "scale_method": "training_range_floor_v1",
            "residual_history": residual_history,
            "train_frac": a.train_frac, "cal_frac": a.cal_frac, "subsample": a.subsample,
            "thr_mult": a.thr_mult, "k_floor": a.k_floor,
            "fit_rows": len(fit), "cal_rows": len(cal),
        }, out / f"{f.stem}.joblib")
        print(f"dataset {f.stem}: fit {len(fit)} rows, calib {len(cal)}, threshold {thr:.2f}", flush=True)


if __name__ == "__main__":
    main()
