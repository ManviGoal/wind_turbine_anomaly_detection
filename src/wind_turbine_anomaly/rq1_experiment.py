"""Chronological, label-blind comparison of the four RQ1 retraining policies.

Run after fit_baseline.py has created model artifacts containing calibration stats:
    python -m wind_turbine_anomaly.rq1_experiment --farm A --role dev
"""
import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .evaluate import (
    DOWNTIME_FILTER_DESCRIPTION,
    exclude_downtime_rows,
    evaluate_dataset,
    summarise,
)
from .scaling import is_near_constant, std_with_floor


POLICIES = ("static", "fixed_schedule", "drift_triggered", "fault_aware_cost_aware")
DEFAULT_CONFIG = {
    "lookback_days": 30,
    "retrain_fit_frac": 0.7,
    "fixed_interval_days": 30,
    "min_retrain_interval_days": 7,
    "input_drift_threshold": 3.0,
    "residual_drift_threshold": 2.5,
    "drift_trigger_threshold": 1.5,
    "fault_guard_z": 5.0,
    "calibration_veto_z": 5.0,
    "fault_guard_days": 7,
    "cost_gate": 1.5,
    "max_retrains_per_year": 12,
    "min_buffer_rows": 1000,
    "min_day_rows": 72,
}


def choose_action(policy, scheduled, severity, guard_active, cooldown_ready, budget_available, config):
    if policy == "static":
        return "none"
    if policy == "fixed_schedule":
        return "retrain" if scheduled else "none"
    if policy == "drift_triggered":
        if severity >= config["drift_trigger_threshold"] and cooldown_ready:
            return "retrain"
        return "none"
    if policy == "fault_aware_cost_aware":
        if severity < config["cost_gate"]:
            return "below_cost_gate"
        if guard_active:
            return "blocked_fault_guard"
        if not budget_available:
            return "blocked_cost_budget"
        if not cooldown_ready:
            return "blocked_cooldown"
        return "retrain"
    raise ValueError(f"unknown policy: {policy}")


def initial_tail(bundle):
    return pd.DataFrame(bundle.get("residual_history", {}), dtype=float)


def residual_batch(bundle, batch):
    targets = bundle["targets"]
    if not targets:
        raise ValueError("model bundle contains no target sensors")
    residuals = pd.DataFrame(index=batch.index)
    for target in targets:
        residuals[target] = batch[target] - bundle["models"][target].predict(batch[bundle["feats"][target]])
    return residuals


def score_residuals(bundle, residuals, tail):
    targets = bundle["targets"]
    previous = tail if tail is not None else pd.DataFrame(columns=targets)
    full = pd.concat([previous, residuals[targets]], ignore_index=True)
    window = int(bundle["window"])
    rolled = full.rolling(window, min_periods=max(1, window // 2)).mean().iloc[len(previous):]
    z = pd.DataFrame({
        target: (rolled[target] - bundle["mu"][target]).abs() / bundle["sd"][target]
        for target in targets
    })
    values = z.fillna(-1).to_numpy()
    scores = values.max(axis=1)
    top = np.asarray(targets)[values.argmax(axis=1)]
    new_tail = full.iloc[-(window - 1):] if window > 1 else full.iloc[0:0]
    return scores, top, new_tail, z


def score_batch(bundle, batch, tail):
    return score_residuals(bundle, residual_batch(bundle, batch), tail)


def input_drift_z(bundle, batch):
    features = bundle.get("drift_features", bundle["features"])
    if not features:
        return 0.0
    observed = batch[features].dropna(axis=1, how="all")
    means = observed.mean().reindex(features)
    mu = pd.Series(bundle["input_mu"]).reindex(features)
    sd = pd.Series(bundle["input_sd"]).reindex(features)
    z = ((means - mu).abs() / sd).replace([np.inf, -np.inf], np.nan)
    z = z.dropna()
    return float(z.nlargest(min(3, len(z))).mean()) if not z.empty else 0.0


def fit_bundle(history, template, train_frac, subsample, thr_mult, k_floor, min_buffer_rows):
    if len(history) < min_buffer_rows:
        return None
    cut = int(len(history) * train_frac)
    fit, cal = history.iloc[:cut:subsample], history.iloc[cut:]
    if fit.empty or cal.empty:
        return None

    models, mu, sd, residual_history, rolls = {}, {}, {}, {}, {}
    feats = template["feats"]
    for target in template["targets"]:
        if is_near_constant(fit[target]):
            continue
        usable = fit[target].notna()
        if not usable.any():
            return None
        model = HistGradientBoostingRegressor(max_iter=150, random_state=0)
        model.fit(fit.loc[usable, feats[target]], fit.loc[usable, target])
        residual = (cal[target] - model.predict(cal[feats[target]])).reset_index(drop=True)
        rolling = residual.rolling(template["window"], min_periods=max(1, template["window"] // 2)).mean()
        if not rolling.notna().any():
            return None
        models[target] = model
        mu[target] = float(rolling.mean())
        sd[target] = std_with_floor(rolling, fit[target])
        rolls[target] = (rolling - mu[target]).abs() / sd[target]
        residual_history[target] = residual.tail(max(0, template["window"] - 1)).tolist()

    if not models:
        return None
    calibration_scores = pd.DataFrame(rolls).max(axis=1).dropna()
    if calibration_scores.empty:
        return None
    prior_model_calibration_z = []
    for target in template["targets"]:
        prior_residual = cal[target] - template["models"][target].predict(
            cal[feats[target]]
        )
        prior_rolling = prior_residual.rolling(
            template["window"],
            min_periods=max(1, template["window"] // 2),
        ).mean()
        prior_model_calibration_z.append(
            (prior_rolling - template["mu"][target]).abs() / template["sd"][target]
        )
    prior_calibration_scores = pd.concat(prior_model_calibration_z, axis=1).max(axis=1).dropna()
    if prior_calibration_scores.empty:
        return None
    features = template["features"]
    input_mu = cal[features].mean().fillna(0.0).astype(float).to_dict()
    input_sd = {
        feature: std_with_floor(cal[feature], fit[feature])
        for feature in features
    }
    drift_features = [
        feature for feature in features if not is_near_constant(fit[feature])
    ]
    candidate_calibration_z = float(calibration_scores.max())
    prior_calibration_z = float(prior_calibration_scores.max())
    return {
        **template,
        "targets": list(models),
        "feats": {target: feats[target] for target in models},
        "models": models,
        "mu": mu,
        "sd": sd,
        "residual_history": residual_history,
        "input_mu": input_mu,
        "input_sd": input_sd,
        "drift_features": drift_features,
        "scale_method": "training_range_floor_v1",
        "thr": float(max(k_floor, thr_mult * calibration_scores.quantile(0.999))),
        "calibration_fault_z": prior_calibration_z,
        "candidate_calibration_fault_z": candidate_calibration_z,
        "prior_model_calibration_z": prior_calibration_z,
    }


def simulate_dataset(
    frame,
    template,
    policy,
    config,
    on_update=None,
    should_stop=None,
    day_delay_seconds=0.0,
):
    normal_train_idx = frame.index[(frame.split == "train") & frame.is_normal_op.astype(bool)]
    cal_end = int(len(normal_train_idx) * (template["train_frac"] + template["cal_frac"]))
    if cal_end >= len(normal_train_idx):
        raise ValueError("baseline fit/calibration fractions leave no monitored training rows")
    monitor_start = int(normal_train_idx[cal_end])
    monitor_frame = frame.loc[monitor_start:].copy()
    if monitor_frame.empty:
        raise ValueError("no rows remain after baseline calibration")

    bundle = template
    tail = initial_tail(bundle)
    decision_tail = initial_tail(bundle)
    last_retrain = monitor_frame.ts.iloc[0].floor("D")
    last_retrain_attempt = last_retrain
    next_schedule = last_retrain + timedelta(days=config["fixed_interval_days"])
    guard_until = pd.Timestamp.min
    retrain_times, scores, decisions, retrains = [], [], [], []
    total_days = monitor_frame.ts.dt.floor("D").nunique()
    model_version = 1

    day_groups = monitor_frame.groupby(monitor_frame.ts.dt.floor("D"), sort=True)
    for day_number, (day, day_rows) in enumerate(day_groups, start=1):
        if should_stop and should_stop():
            break
        if day_rows.empty:
            continue
        day_residuals = residual_batch(bundle, day_rows)
        score, top_sensor, tail, _ = score_residuals(bundle, day_residuals, tail)
        output = day_rows[["dataset_id", "row", "ts", "split", "status", "is_normal_op"]].copy()
        output["score"] = score
        output["top_sensor"] = top_sensor
        output["thr"] = bundle["thr"]
        scores.append(output)

        normal_mask = day_rows.is_normal_op.astype(bool).to_numpy()
        normal_rows = day_rows.loc[normal_mask]
        enough_normal_rows = len(normal_rows) >= config["min_day_rows"]
        guard_active = day < guard_until
        if enough_normal_rows:
            normal_residuals = day_residuals.loc[normal_rows.index]
            normal_score, _, decision_tail, _ = score_residuals(
                bundle, normal_residuals, decision_tail
            )
            input_z = input_drift_z(bundle, normal_rows)
            residual_z = float(np.max(normal_score[normal_score >= 0])) if np.any(normal_score >= 0) else 0.0
            severity = max(
                input_z / config["input_drift_threshold"],
                residual_z / config["residual_drift_threshold"],
            )
            if residual_z >= config["fault_guard_z"]:
                guard_until = max(guard_until, day + timedelta(days=config["fault_guard_days"]))
            guard_active = day < guard_until
        else:
            input_z = residual_z = severity = np.nan
        scheduled = (
            enough_normal_rows
            and policy == "fixed_schedule"
            and day >= next_schedule
        )
        cooldown_ready = (day - last_retrain_attempt).total_seconds() >= (
            config["min_retrain_interval_days"] * 86400
        )
        budget_available = sum(
            stamp > day - timedelta(days=365) for stamp in retrain_times
        ) < config["max_retrains_per_year"]
        action = (
            choose_action(
                policy, scheduled, severity, guard_active, cooldown_ready, budget_available, config
            )
            if enough_normal_rows else "insufficient_daily_rows"
        )
        if scheduled:
            next_schedule = day + timedelta(days=config["fixed_interval_days"])
        decisions.append({
            "dataset_id": int(day_rows.dataset_id.iloc[0]),
            "policy": policy,
            "day": day,
            "rows_scored": len(day_rows),
            "normal_rows": len(normal_rows),
            "input_drift_z": input_z,
            "residual_drift_z": residual_z,
            "severity": severity,
            "fault_guard_active": guard_active,
            "scheduled": scheduled,
            "action": action,
        })
        if on_update:
            on_update({
                "type": "day",
                "day": day,
                "day_number": day_number,
                "total_days": total_days,
                "rows_scored": len(day_rows),
                "normal_rows": len(normal_rows),
                "score": float(np.max(score)) if len(score) else np.nan,
                "threshold": float(bundle["thr"]),
                "top_sensor": str(top_sensor[int(np.argmax(score))]) if len(score) else "",
                "input_drift_z": input_z,
                "residual_drift_z": residual_z,
                "severity": severity,
                "fault_guard_active": guard_active,
                "action": action,
                "status_counts": {
                    int(status): int(count)
                    for status, count in day_rows.status.value_counts().items()
                },
                "model_version": model_version,
            })
        if action != "retrain":
            if day_delay_seconds > 0:
                time.sleep(day_delay_seconds)
            continue

        end_time = day_rows.ts.max()
        start_time = end_time - timedelta(days=config["lookback_days"])
        history = frame[
            (frame.ts >= start_time) & (frame.ts <= end_time) & frame.is_normal_op.astype(bool)
        ]
        if len(history) < config["min_buffer_rows"]:
            retrains.append({
                "dataset_id": int(day_rows.dataset_id.iloc[0]), "policy": policy,
                "timestamp": end_time, "status": "skipped_insufficient_history",
                "rows_used": len(history), "fit_seconds": 0.0,
            })
            if on_update:
                on_update({
                    "type": "retraining_skipped",
                    "day": day,
                    "reason": "insufficient_normal_history",
                    "rows_used": len(history),
                    "model_version": model_version,
                })
            if day_delay_seconds > 0:
                time.sleep(day_delay_seconds)
            continue

        if on_update:
            on_update({
                "type": "retraining_started",
                "day": day,
                "rows_used": len(history),
                "from_version": model_version,
            })
        started = time.perf_counter()
        updated = fit_bundle(
            history, bundle, config["retrain_fit_frac"], template["subsample"],
            template["thr_mult"], template["k_floor"], config["min_buffer_rows"],
        )
        elapsed = time.perf_counter() - started
        if updated is None:
            retrains.append({
                "dataset_id": int(day_rows.dataset_id.iloc[0]), "policy": policy,
                "timestamp": end_time, "status": "skipped_unusable_history",
                "rows_used": len(history), "fit_seconds": elapsed,
            })
            if on_update:
                on_update({
                    "type": "retraining_skipped",
                    "day": day,
                    "reason": "unusable_normal_history",
                    "rows_used": len(history),
                    "fit_seconds": elapsed,
                    "model_version": model_version,
                })
            if day_delay_seconds > 0:
                time.sleep(day_delay_seconds)
            continue
        last_retrain_attempt = day
        calibration_fault_suspected = (
            updated["prior_model_calibration_z"] >= config["calibration_veto_z"]
        )
        calibration_guard_miss = calibration_fault_suspected and not guard_active
        calibration_veto_applied = (
            policy == "fault_aware_cost_aware" and calibration_fault_suspected
        )
        if calibration_veto_applied:
            retrains.append({
                "dataset_id": int(day_rows.dataset_id.iloc[0]), "policy": policy,
                "timestamp": end_time, "status": "rejected_calibration_fault",
                "rows_used": len(history), "fit_seconds": elapsed,
                "fault_guard_z": config["fault_guard_z"],
                "calibration_veto_z": config["calibration_veto_z"],
                "fault_guard_active_before_retrain": guard_active,
                "calibration_fault_suspected": calibration_fault_suspected,
                "calibration_guard_miss": calibration_guard_miss,
                "calibration_veto_applied": True,
                "calibration_fault_z": updated["calibration_fault_z"],
                "candidate_calibration_fault_z": updated["candidate_calibration_fault_z"],
                "prior_model_calibration_z": updated["prior_model_calibration_z"],
            })
            if on_update:
                on_update({
                    "type": "retraining_rejected",
                    "day": day,
                    "reason": "prior_model_calibration_fault",
                    "rows_used": len(history),
                    "fit_seconds": elapsed,
                    "model_version": model_version,
                    "fault_guard_z": config["fault_guard_z"],
                    "calibration_veto_z": config["calibration_veto_z"],
                    "calibration_fault_z": updated["calibration_fault_z"],
                    "candidate_calibration_fault_z": updated["candidate_calibration_fault_z"],
                    "prior_model_calibration_z": updated["prior_model_calibration_z"],
                    "fault_guard_active_before_retrain": guard_active,
                    "calibration_guard_miss": calibration_guard_miss,
                })
            if day_delay_seconds > 0:
                time.sleep(day_delay_seconds)
            continue
        bundle = updated
        tail = initial_tail(bundle)
        decision_tail = initial_tail(bundle)
        last_retrain = day
        retrain_times.append(day)
        previous_version = model_version
        model_version += 1
        retrains.append({
            "dataset_id": int(day_rows.dataset_id.iloc[0]), "policy": policy,
            "timestamp": end_time, "status": "retrained",
            "rows_used": len(history), "fit_seconds": elapsed,
            "fault_guard_z": config["fault_guard_z"],
            "calibration_veto_z": config["calibration_veto_z"],
            "fault_guard_active_before_retrain": guard_active,
            "calibration_fault_suspected": calibration_fault_suspected,
            "calibration_guard_miss": calibration_guard_miss,
            "calibration_veto_applied": False,
            "calibration_fault_z": updated["calibration_fault_z"],
            "candidate_calibration_fault_z": updated["candidate_calibration_fault_z"],
            "prior_model_calibration_z": updated["prior_model_calibration_z"],
        })
        if on_update:
            on_update({
                "type": "retraining_complete",
                "day": day,
                "rows_used": len(history),
                "fit_seconds": elapsed,
                "from_version": previous_version,
                "model_version": model_version,
                "threshold": float(bundle["thr"]),
                "fault_guard_z": config["fault_guard_z"],
                "calibration_veto_z": config["calibration_veto_z"],
                "fault_guard_active_before_retrain": guard_active,
                "calibration_fault_suspected": calibration_fault_suspected,
                "calibration_guard_miss": calibration_guard_miss,
                "calibration_veto_applied": False,
                "calibration_fault_z": updated["calibration_fault_z"],
                "candidate_calibration_fault_z": updated["candidate_calibration_fault_z"],
                "prior_model_calibration_z": updated["prior_model_calibration_z"],
            })
        if day_delay_seconds > 0:
            time.sleep(day_delay_seconds)

    if not scores:
        return pd.DataFrame(), pd.DataFrame(retrains), pd.DataFrame(decisions)
    return pd.concat(scores, ignore_index=True), pd.DataFrame(retrains), pd.DataFrame(decisions)


def load_config(path):
    config = dict(DEFAULT_CONFIG)
    if path:
        with open(path, encoding="utf-8") as f:
            config.update(json.load(f))
    for key, value in config.items():
        if key.endswith("_days") or key.endswith("_rows") or key == "max_retrains_per_year":
            if value <= 0:
                raise ValueError(f"{key} must be positive")
    for key in ("input_drift_threshold", "residual_drift_threshold", "drift_trigger_threshold",
                "fault_guard_z", "calibration_veto_z", "cost_gate"):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not 0 < config["retrain_fit_frac"] < 1:
        raise ValueError("retrain_fit_frac must be between 0 and 1")
    return config


def main():
    parser = argparse.ArgumentParser(description="Run the four label-blind RQ1 policies.")
    parser.add_argument("--farm", default="A")
    parser.add_argument("--role", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--datasets", nargs="*", type=int, default=[])
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    parser.add_argument("--config", type=Path, help="frozen policy settings JSON")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    prepared = args.prepared or Path("data/prepared") / args.farm
    models_dir = args.models or Path("models") / args.farm
    out_dir = args.out or Path("results") / args.farm
    manifest_path = args.manifest or prepared / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    split = pd.read_csv(args.split)
    split = split[split.farm == args.farm].set_index("dataset_id").role
    manifest["role"] = manifest.dataset_id.map(split)
    if manifest.role.isna().any():
        missing_ids = manifest.loc[manifest.role.isna(), "dataset_id"].tolist()
        raise ValueError(f"split file has no role for datasets {missing_ids}")
    selected = manifest[manifest.role == args.role] if args.role != "all" else manifest
    if args.datasets:
        selected = selected[selected.dataset_id.isin(args.datasets)]
    if selected.empty:
        raise ValueError(f"no datasets selected for farm {args.farm}, role {args.role}")

    config = load_config(args.config)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / f"rq1_config_{args.role}.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    per_dataset, all_retrains, all_decisions = [], [], []
    for policy in args.policies:
        policy_scores = []
        for _, event in selected.iterrows():
            dataset_id = int(event.dataset_id)
            model_path = models_dir / f"{dataset_id}.joblib"
            data_path = prepared / f"{dataset_id}.parquet"
            if not model_path.exists() or not data_path.exists():
                raise FileNotFoundError(f"missing model or prepared data for dataset {dataset_id}: {model_path}, {data_path}")
            bundle = joblib.load(model_path)
            required = ("features", "input_mu", "input_sd", "residual_history", "train_frac", "cal_frac",
                        "subsample", "thr_mult", "k_floor", "scale_method", "drift_features")
            missing = [key for key in required if key not in bundle]
            if missing:
                raise ValueError(
                    f"{model_path} lacks {missing}; rerun fit_baseline.py with the updated code"
                )
            frame = pd.read_parquet(data_path).reset_index(drop=True)
            frame["row"] = np.arange(len(frame))
            frame["ts"] = pd.to_datetime(frame.ts)
            scores, retrains, decisions = simulate_dataset(frame, bundle, policy, config)
            if scores.empty or not (scores.split != "train").any():
                raise ValueError(
                    f"dataset {dataset_id} has no prediction scores under {policy}; "
                    "check its split labels and baseline calibration"
                )
            policy_scores.append(scores)
            if not retrains.empty:
                all_retrains.append(retrains)
            if not decisions.empty:
                all_decisions.append(decisions)

            prediction = scores[scores.split != "train"]
            metrics = evaluate_dataset(prediction, event, persist=36)
            without_downtime = evaluate_dataset(
                exclude_downtime_rows(prediction), event, persist=36
            )
            metrics.update({
                f"without_downtime_{key}": value
                for key, value in without_downtime.items()
            })
            successful = retrains[retrains.status == "retrained"] if not retrains.empty else retrains
            attempted = (
                retrains[retrains.status != "skipped_insufficient_history"]
                if not retrains.empty else retrains
            )
            metrics.update({
                "farm": args.farm,
                "dataset_id": dataset_id,
                "asset_id": event.asset_id,
                "role": event.role,
                "event_label": event.event_label,
                "event_description": event.event_description,
                "policy": policy,
                "downtime_exclusion": DOWNTIME_FILTER_DESCRIPTION,
                "retrain_count": len(successful),
                "retrain_attempt_count": len(attempted),
                "retrain_seconds": float(attempted.fit_seconds.sum()) if not attempted.empty else 0.0,
                "retrain_rows": int(attempted.rows_used.sum()) if not attempted.empty else 0,
                "calibration_guard_misses": int(
                    retrains.get("calibration_guard_miss", pd.Series(dtype=bool)).fillna(False).sum()
                ) if not retrains.empty else 0,
                "calibration_veto_count": int(
                    (retrains.status == "rejected_calibration_fault").sum()
                ) if not retrains.empty else 0,
            })
            per_dataset.append(metrics)
            print(f"{policy}: dataset {dataset_id}, scored {len(scores)} rows, retrains {len(successful)}", flush=True)
        pd.concat(policy_scores, ignore_index=True).to_csv(
            out_dir / f"scores_rq1_{args.role}_{policy}.csv", index=False
        )

    detail = pd.DataFrame(per_dataset)
    detail_path = out_dir / f"rq1_{args.role}_per_dataset.csv"
    detail.to_csv(detail_path, index=False)
    summaries = []
    for (policy, role), group in detail.groupby(["policy", "role"]):
        summary = summarise(group)
        summary.update({
            "policy": policy,
            "role": role,
            "retrain_count": int(group.retrain_count.sum()),
            "retrain_attempt_count": int(group.retrain_attempt_count.sum()),
            "retrain_seconds": round(float(group.retrain_seconds.sum()), 3),
            "mean_retrains_per_dataset": float(group.retrain_count.mean()),
            "retrain_rows": int(group.retrain_rows.sum()),
            "calibration_guard_misses": int(group.calibration_guard_misses.sum()),
            "calibration_veto_count": int(group.calibration_veto_count.sum()),
            "downtime_exclusion": DOWNTIME_FILTER_DESCRIPTION,
        })
        summaries.append(summary)
    summary_df = pd.DataFrame(summaries)
    summary_path = out_dir / f"rq1_{args.role}_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    if all_retrains:
        pd.concat(all_retrains, ignore_index=True).to_csv(
            out_dir / f"rq1_{args.role}_retraining_log.csv", index=False
        )
    if all_decisions:
        pd.concat(all_decisions, ignore_index=True).to_csv(
            out_dir / f"rq1_{args.role}_decision_log.csv", index=False
        )
    print(summary_df.round(3).to_string(index=False))
    print(f"saved {detail_path} and {summary_path}")


if __name__ == "__main__":
    main()
