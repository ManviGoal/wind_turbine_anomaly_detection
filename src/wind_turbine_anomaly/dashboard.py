"""Streamlit dashboard for an accelerated, three-farm RQ1 demonstration."""
import queue
import threading
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from wind_turbine_anomaly.evaluate import (
    DOWNTIME_FILTER_DESCRIPTION,
    exclude_downtime_rows,
    evaluate_dataset,
)
from wind_turbine_anomaly.rq1_experiment import (
    POLICIES,
    load_config,
    simulate_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
FARMS = ("A", "B", "C")
POLICY_LABELS = {
    "static": "Static",
    "fixed_schedule": "Fixed schedule",
    "drift_triggered": "Drift-triggered",
    "fault_aware_cost_aware": "Fault-aware / cost-aware",
}


def available_datasets(farm):
    prepared = ROOT / "data" / "prepared" / farm
    models = ROOT / "models" / farm
    model_ids = {int(p.stem) for p in models.glob("*.joblib") if p.stem.isdigit()}
    data_ids = {int(p.stem) for p in prepared.glob("*.parquet") if p.stem.isdigit()}
    return sorted(model_ids & data_ids)


def default_dataset(farm, dataset_ids):
    manifest_path = ROOT / "data" / "prepared" / farm / "manifest.csv"
    if manifest_path.exists() and dataset_ids:
        manifest = pd.read_csv(manifest_path)
        fault_ids = manifest.loc[
            (manifest.event_label == "anomaly") & manifest.dataset_id.isin(dataset_ids),
            "dataset_id",
        ]
        if not fault_ids.empty:
            return int(fault_ids.iloc[0])
    return dataset_ids[0] if dataset_ids else None


def run_farm(farm, dataset_id, policy, config, delay, run_id, event_queue, stop_event):
    prepared = ROOT / "data" / "prepared" / farm
    model_path = ROOT / "models" / farm / f"{dataset_id}.joblib"
    frame_path = prepared / f"{dataset_id}.parquet"
    manifest_path = prepared / "manifest.csv"

    try:
        bundle = joblib.load(model_path)
        if bundle.get("scale_method") != "training_range_floor_v1":
            raise ValueError(
                f"{model_path} uses outdated scaling; rerun fit_baseline.py for Farm {farm}"
            )
        frame = pd.read_parquet(frame_path).reset_index(drop=True)
        frame["row"] = range(len(frame))
        frame["ts"] = pd.to_datetime(frame.ts)
        manifest = pd.read_csv(manifest_path)
        matching = manifest[manifest.dataset_id == dataset_id]
        if matching.empty:
            raise ValueError(f"dataset {dataset_id} is missing from {manifest_path}")
        event = matching.iloc[0]

        def publish(update):
            event_queue.put({
                **update,
                "farm": farm,
                "dataset_id": dataset_id,
            })

        scores, retrains, decisions = simulate_dataset(
            frame,
            bundle,
            policy,
            config,
            on_update=publish,
            should_stop=stop_event.is_set,
            day_delay_seconds=delay,
        )

        output_dir = ROOT / "results" / "demo_runs" / run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{farm}_{dataset_id}_{policy}"
        if not scores.empty:
            scores.to_csv(output_dir / f"scores_{prefix}.csv", index=False)
        if not retrains.empty:
            retrains.to_csv(output_dir / f"retraining_{prefix}.csv", index=False)
        if not decisions.empty:
            decisions.to_csv(output_dir / f"decisions_{prefix}.csv", index=False)

        if stop_event.is_set():
            event_queue.put({
                "type": "stopped",
                "farm": farm,
                "dataset_id": dataset_id,
                "scores_written": not scores.empty,
            })
            return
        if scores.empty or not (scores.split != "train").any():
            raise ValueError(
                f"dataset {dataset_id} produced no prediction-period scores; "
                "check the prepared data and baseline model"
            )

        metrics = evaluate_dataset(scores[scores.split != "train"], event, persist=36)
        without_downtime = evaluate_dataset(
            exclude_downtime_rows(scores[scores.split != "train"]),
            event,
            persist=36,
        )
        metrics.update({
            f"without_downtime_{key}": value
            for key, value in without_downtime.items()
        })
        metrics.update({
            "downtime_exclusion": DOWNTIME_FILTER_DESCRIPTION,
            "event_label": event.event_label,
            "event_description": event.event_description,
            "retrain_count": int((retrains.status == "retrained").sum()) if not retrains.empty else 0,
            "retrain_attempt_count": int(
                (retrains.status != "skipped_insufficient_history").sum()
            ) if not retrains.empty else 0,
            "retrain_seconds": float(
                retrains.loc[retrains.status != "skipped_insufficient_history", "fit_seconds"].sum()
            ) if not retrains.empty else 0.0,
            "calibration_guard_misses": int(
                retrains.get("calibration_guard_miss", pd.Series(dtype=bool)).fillna(False).sum()
            ) if not retrains.empty else 0,
            "calibration_veto_count": int(
                (retrains.status == "rejected_calibration_fault").sum()
            ) if not retrains.empty else 0,
        })
        pd.DataFrame([metrics]).to_csv(output_dir / f"metrics_{prefix}.csv", index=False)
        event_queue.put({
            "type": "complete",
            "farm": farm,
            "dataset_id": dataset_id,
            "metrics": metrics,
            "output_dir": str(output_dir),
        })
    except Exception as exc:
        event_queue.put({
            "type": "error",
            "farm": farm,
            "dataset_id": dataset_id,
            "message": f"{type(exc).__name__}: {exc}",
        })
    finally:
        event_queue.put({"type": "worker_finished", "farm": farm, "dataset_id": dataset_id})


def new_run(selections, policy, config, delay):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    event_queue = queue.Queue()
    stop_event = threading.Event()
    state = {
        "run_id": run_id,
        "policy": policy,
        "queue": event_queue,
        "stop_event": stop_event,
        "farms": {
            farm: {
                "dataset_id": dataset_id,
                "status": "Starting",
                "progress": 0.0,
                "history": [],
                "events": [],
                "training": False,
                "model_version": 1,
                "metrics": None,
                "error": None,
            }
            for farm, dataset_id in selections.items()
        },
        "threads": [],
        "event_log": [],
    }
    for farm, dataset_id in selections.items():
        thread = threading.Thread(
            target=run_farm,
            args=(farm, dataset_id, policy, config, delay, run_id, event_queue, stop_event),
            daemon=True,
            name=f"demo-{farm}-{dataset_id}",
        )
        state["threads"].append(thread)
        thread.start()
    return state


def drain_updates(state):
    while True:
        try:
            update = state["queue"].get_nowait()
        except queue.Empty:
            break
        farm_state = state["farms"].get(update.get("farm"))
        if farm_state is None:
            continue
        kind = update["type"]
        if kind == "day":
            farm_state.update({
                "status": "Streaming",
                "progress": update["day_number"] / max(update["total_days"], 1),
                "current": update,
            })
            farm_state["history"].append({
                "time": pd.Timestamp(update["day"]),
                "score": float(update["score"]),
                "threshold": float(update["threshold"]),
            })
            farm_state["history"] = farm_state["history"][-180:]
        elif kind == "retraining_started":
            farm_state["training"] = True
            farm_state["status"] = f"Retraining v{update['from_version']}..."
            farm_state["events"].append({
                "time": str(update["day"]),
                "event": "Retraining started",
                "model": update["from_version"],
                "rows": update["rows_used"],
                "seconds": None,
            })
        elif kind == "retraining_complete":
            farm_state["training"] = False
            farm_state["model_version"] = update["model_version"]
            farm_state["status"] = f"Model v{update['model_version']} active"
            farm_state["events"].append({
                "time": str(update["day"]),
                "event": f"Retrained v{update['from_version']} → v{update['model_version']}",
                "model": update["model_version"],
                "rows": update["rows_used"],
                "seconds": round(update["fit_seconds"], 2),
                "calibration_fault_suspected": update["calibration_fault_suspected"],
                "calibration_guard_miss": update["calibration_guard_miss"],
                "calibration_veto_applied": update["calibration_veto_applied"],
                "calibration_fault_z": update["calibration_fault_z"],
                "candidate_calibration_fault_z": update["candidate_calibration_fault_z"],
                "prior_model_calibration_z": update["prior_model_calibration_z"],
                "fault_guard_z": update["fault_guard_z"],
                "calibration_veto_z": update["calibration_veto_z"],
            })
        elif kind == "retraining_rejected":
            farm_state["training"] = False
            farm_state["status"] = "Candidate rejected by calibration guard"
            farm_state["events"].append({
                "time": str(update["day"]),
                "event": "Candidate rejected by calibration guard",
                "model": update["model_version"],
                "rows": update["rows_used"],
                "seconds": round(update["fit_seconds"], 2),
                "calibration_guard_miss": update["calibration_guard_miss"],
                "calibration_fault_z": update["calibration_fault_z"],
                "candidate_calibration_fault_z": update["candidate_calibration_fault_z"],
                "prior_model_calibration_z": update["prior_model_calibration_z"],
                "fault_guard_z": update["fault_guard_z"],
                "calibration_veto_z": update["calibration_veto_z"],
            })
        elif kind == "retraining_skipped":
            farm_state["training"] = False
            farm_state["events"].append({
                "time": str(update["day"]),
                "event": f"Retraining skipped: {update['reason']}",
                "model": update["model_version"],
                "rows": update["rows_used"],
                "seconds": round(update.get("fit_seconds", 0.0), 2),
            })
        elif kind == "complete":
            farm_state["progress"] = 1.0
            farm_state["status"] = "Replay complete"
            farm_state["metrics"] = update["metrics"]
            farm_state["output_dir"] = update["output_dir"]
        elif kind == "stopped":
            farm_state["status"] = "Stopped"
        elif kind == "error":
            farm_state["status"] = "Error"
            farm_state["error"] = update["message"]
        elif kind == "worker_finished":
            farm_state["finished"] = True
        if kind != "worker_finished":
            entry = {
                "farm": update["farm"],
                "dataset": update["dataset_id"],
                "event": kind.replace("_", " "),
                "day": str(update.get("day", "")),
                "action": update.get("action", ""),
            }
            state["event_log"].append(entry)
            state["event_log"] = state["event_log"][-100:]


def render_farm(farm, farm_state):
    st.subheader(f"Farm {farm} · Dataset {farm_state['dataset_id']}")
    st.caption(farm_state["status"])
    st.progress(min(max(farm_state["progress"], 0.0), 1.0))

    current = farm_state.get("current", {})
    if current:
        st.metric("Latest daily max score", f"{current['score']:.2f}", f"threshold {current['threshold']:.2f}")
        st.caption(
            f"{current['day'].date()} · {current['rows_scored']} rows · "
            f"top sensor {current['top_sensor']} · "
            f"severity {current['severity']:.2f}"
        )
        status_counts = ", ".join(
            f"status {status}: {count}"
            for status, count in sorted(current["status_counts"].items())
        )
        st.caption(f"Status mix: {status_counts or 'no rows'}")
        st.caption(f"Policy action: **{current['action']}**")
    else:
        st.info("Waiting for the first replay batch.")

    if farm_state["training"]:
        latest = farm_state["events"][-1]
        st.warning(
            f"Retraining now · {latest['rows']:,} normal-operation rows · "
            f"model v{latest['model']} → next version"
        )
    elif farm_state["events"]:
        latest = farm_state["events"][-1]
        if latest["event"].startswith("Retrained"):
            st.success(
                f"{latest['event']} · {latest['rows']:,} rows · "
                f"{latest['seconds']:.2f}s"
            )
            if latest.get("calibration_guard_miss"):
                st.warning(
                    "Prior-model calibration residual exceeded the calibration veto "
                    f"threshold ({latest['calibration_veto_z']:.1f} z); the daily "
                    f"guard threshold was {latest['fault_guard_z']:.1f} z."
                )
        elif latest["event"].startswith("Candidate rejected"):
            st.warning(
                f"Candidate not activated · prior-model calibration residual "
                f"{latest['calibration_fault_z']:.2f} z reached the calibration "
                f"veto threshold ({latest['calibration_veto_z']:.1f} z)."
            )

    history = farm_state["history"]
    if len(history) > 1:
        chart = pd.DataFrame(history).set_index("time")
        st.line_chart(chart[["score", "threshold"]], height=220)
    elif history:
        st.caption("Score chart appears after the next simulated day.")

    metrics = farm_state.get("metrics")
    if metrics:
        detected = metrics.get("detected")
        if pd.notna(detected):
            st.metric("Fault event detected", "Yes" if detected else "No")
            st.caption(
                f"Lead time: {metrics.get('lead_days', float('nan')):.2f} days · "
                f"False alarms: {metrics.get('false_alarms', 0)} "
                f"(excluding downtime: {metrics.get('without_downtime_false_alarms', 0)}) · "
                f"Retrains: {metrics.get('retrain_count', 0)} "
                f"(vetoes: {metrics.get('calibration_veto_count', 0)}, "
                f"guard misses: {metrics.get('calibration_guard_misses', 0)})"
            )
        else:
            st.metric("Fault event detected", "N/A — normal dataset")
            st.caption(
                f"False alarms: {metrics.get('false_alarms', 0)} "
                f"(excluding downtime: {metrics.get('without_downtime_false_alarms', 0)}) · "
                f"Retrains: {metrics.get('retrain_count', 0)} "
                f"(vetoes: {metrics.get('calibration_veto_count', 0)}, "
                f"guard misses: {metrics.get('calibration_guard_misses', 0)})"
            )
        st.caption(
            f"Evaluation label (shown after replay): {metrics['event_label']} "
            f"{'— ' + str(metrics['event_description']) if pd.notna(metrics['event_description']) else ''}"
        )
        st.caption(f"Downtime filter: {metrics['downtime_exclusion']}")
        st.caption(f"Saved run output: `{farm_state['output_dir']}`")
    if farm_state.get("error"):
        st.error(farm_state["error"])


st.set_page_config(
    page_title="Wind Turbine Retraining Demo",
    page_icon="🌬️",
    layout="wide",
)
st.title("Adaptive Retraining · Three-Farm Replay")
st.markdown(
    "Accelerated replay of anonymized CARE To Compare data through the normal-behaviour "
    "model and one selected retraining policy. This is a historical-data demonstration, "
    "not live turbine telemetry."
)
st.info(
    "Fault labels are kept out of scoring and policy decisions. They are shown only "
    "after a dataset finishes, for event-level evaluation."
)

with st.sidebar:
    st.header("Demo controls")
    selected = {}
    missing_farms = []
    for farm in FARMS:
        ids = available_datasets(farm)
        if not ids:
            missing_farms.append(farm)
            st.error(
                f"Farm {farm} has no prepared data/model pair. Prepare the farm and run "
                "`fit_baseline.py` for it first."
            )
            continue
        default = default_dataset(farm, ids)
        index = ids.index(default) if default in ids else 0
        selected[farm] = st.selectbox(
            f"Farm {farm} dataset",
            ids,
            index=index,
            format_func=lambda dataset_id: f"Dataset {dataset_id}",
            key=f"dataset_{farm}",
        )
    policy = st.selectbox(
        "Retraining policy",
        POLICIES,
        index=POLICIES.index("fault_aware_cost_aware"),
        format_func=lambda key: POLICY_LABELS[key],
    )
    day_delay = st.slider(
        "Pause per simulated day (seconds)",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        help="Increase this to slow the replay and make policy actions easier to present.",
    )
    config_path_text = st.text_input(
        "Optional frozen policy config",
        value="",
        help="Leave blank to use the project's default policy settings.",
    )

@st.fragment(run_every=1)
def live_dashboard():
    state = st.session_state.get("demo_state")
    active = bool(
        state and any(thread.is_alive() for thread in state.get("threads", []))
    )
    start_col, stop_col, status_col = st.columns([1, 1, 3])
    with start_col:
        with st.form("start_demo_form"):
            start = st.form_submit_button(
                "Start three-farm replay",
                type="primary",
                disabled=active or bool(missing_farms) or len(selected) != len(FARMS),
                use_container_width=True,
            )
    with stop_col:
        stop = st.button(
            "Stop replay",
            disabled=not active,
            use_container_width=True,
        )
    with status_col:
        if state:
            st.caption(f"Run `{state['run_id']}` · {POLICY_LABELS[state['policy']]}")

    if start:
        try:
            config = load_config(Path(config_path_text) if config_path_text.strip() else None)
            st.session_state["demo_state"] = new_run(selected, policy, config, day_delay)
            state = st.session_state["demo_state"]
        except Exception as exc:
            st.error(f"Could not start replay: {type(exc).__name__}: {exc}")
    if stop and state:
        state["stop_event"].set()
        st.warning("Stop requested; workers will finish their current day.")

    state = st.session_state.get("demo_state")
    if not state:
        st.info("Select one dataset per farm and start the replay.")
        return
    drain_updates(state)
    farm_columns = st.columns(3)
    for column, farm in zip(farm_columns, FARMS):
        with column:
            render_farm(farm, state["farms"][farm])

    if state["event_log"]:
        st.subheader("Recent stream and policy events")
        st.dataframe(
            pd.DataFrame(state["event_log"]).tail(20),
            use_container_width=True,
            hide_index=True,
        )

live_dashboard()
