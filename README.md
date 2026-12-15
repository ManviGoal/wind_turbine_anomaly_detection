# CARE To Compare: streaming wind-turbine anomaly detection

This project evaluates RQ1 for the dissertation **“Adaptive Retraining for Streaming
Wind Turbine Anomaly Detection”** using average signals from the CARE To Compare dataset.
It fits per-dataset gradient-boosted normal-behaviour models, monitors rolling residuals,
and compares four retraining policies:

1. **Static** — keep the initial model.
2. **Fixed schedule** — retrain every 30 days.
3. **Drift-triggered** — retrain when normalized input or residual drift reaches 1.0,
   with a 7-day minimum interval.
4. **Fault-aware/cost-aware (proposed)** — require drift severity of at least 1.5, no
   active residual fault guard, a 7-day minimum interval, and available budget within
   the limit of 12 retrains per dataset per rolling year.

The thresholds and cost budget are starting settings to tune on Farm A development data,
not established optima. The policy decision log records daily input/residual drift,
guard state, and action. Retraining cost is reported as retrain count, rows used, and
measured fit time.

## Data flow and evaluation

The policy experiment reads prepared Parquet files in chronological daily batches. Each
policy sees the same data, making the replay deterministic and independent of Kafka
availability. Event labels are not part of policy decisions; they are used only during
evaluation.

Initial models fit on the first 60% of normal-operation training rows and calibrate on
the next 10%. Policies then score all status rows in the remaining training stream and
prediction period, including service and downtime; otherwise labelled failures that
occur entirely during downtime would be excluded from detection evaluation. Adaptive
retraining still uses only the previous 30 days of normal-operation rows, with 70% used
for fitting and the remaining 30% for recalibration. Alarms require 36 contiguous
10-minute scored source rows above threshold.

Reported metrics are event-level detection rate with Wilson 95% confidence intervals,
lead time, false alarms per turbine-month, and retraining cost. These are simplified
research metrics, **not** the official CARE score.

## End-to-end quick start (Windows PowerShell)

### 1. Download and place the dataset locally

The dataset is not included in this repository. Download it from
[Wind Turbine SCADA Data For Early Fault Detection on Zenodo](https://zenodo.org/records/15846963)
and extract the three farm directories under the project’s `data\` directory. The
expected input paths are `data\Wind Farm A`, `data\Wind Farm B`, and `data\Wind Farm C`,
each containing its farm’s `datasets` directory and metadata CSV files
(`event_info.csv` and `feature_description.csv`).

Keep the downloaded data and generated files local: `/data/`, `/models/`, `/results/`,
and `/care_out/` are excluded from Git. The preparation, fitting, and dashboard steps
below create the required local artifacts.

### 2. Install and prepare

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .

# Prepare the downloaded farm data once, unless manifests are current
python -m wind_turbine_anomaly.prepare_care --farm-dir "data\Wind Farm A" --farm A
python -m wind_turbine_anomaly.prepare_care --farm-dir "data\Wind Farm B" --farm B
python -m wind_turbine_anomaly.prepare_care --farm-dir "data\Wind Farm C" --farm C

# Farm A is split by turbine; Farms B/C are test-only
python -m wind_turbine_anomaly.split --farms A B C --dev-farms A

# Rerun to create artifacts with the current calibration metadata
python -m wind_turbine_anomaly.fit_baseline --farm A --farm-dir "data\Wind Farm A"
python -m wind_turbine_anomaly.fit_baseline --farm B --farm-dir "data\Wind Farm B"
python -m wind_turbine_anomaly.fit_baseline --farm C --farm-dir "data\Wind Farm C"

# Tune on Farm A development data first
python -m wind_turbine_anomaly.rq1_experiment --farm A --role dev
```

Review `results\A\rq1_dev_summary.csv`. Freeze the settings in
`results\A\rq1_config_dev.json` before evaluating held-out data:

```powershell
python -m wind_turbine_anomaly.rq1_experiment --farm A --role test --config results\A\rq1_config_dev.json
python -m wind_turbine_anomaly.rq1_experiment --farm B --role test --config results\A\rq1_config_dev.json
python -m wind_turbine_anomaly.rq1_experiment --farm C --role test --config results\A\rq1_config_dev.json
```

Each farm's `results` folder contains role-specific policy scores, per-dataset metrics,
summary metrics, the settings used, and retraining/decision logs. The runner errors if a
selected dataset has no prediction-period scores; this prevents an incomplete run from
appearing to be a completed evaluation.

See [RUN_STEPS.md](./RUN_STEPS.md) for detailed run instructions, policy defaults,
output descriptions, and an optional Docker/Kafka transport smoke test. Kafka is not
required for the RQ1 policy comparison.

## Project layout

```text
src\wind_turbine_anomaly\  Python package and command-line modules
tests\                    Focused unit tests
data\                     Public source data, prepared datasets, and splits
models\                   Per-dataset fitted models
results\                  Scores, metrics, and policy logs
requirements.txt          Runtime dependencies
pyproject.toml            Editable package/install configuration
docker-compose.yml        Optional local Kafka broker
```

Run package commands as `python -m wind_turbine_anomaly.<module>` from the project
root. Important modules include `prepare_care`, `split`, `fit_baseline`,
`rq1_experiment`, `score_stream`, and `kafka_replay`.

## Interactive three-farm demo

After preparing all farms and fitting their baseline models, launch the local dashboard
from the project root with the project's virtual environment activated. If you have not
installed the package into that environment yet, run `python -m pip install -e .` first.

```powershell
python -m streamlit run src\wind_turbine_anomaly\dashboard.py
```

Open the local URL Streamlit prints (normally `http://localhost:8501`). Select a
dataset per farm and a policy, then start the accelerated replay. The charts show
daily anomaly scores and thresholds; policy decisions and retraining status are
updated while each farm replays. Completed runs save scores, decisions, retraining
logs, and evaluation metrics under `results\demo_runs\<run-id>\`.

The default dataset choices favor fault-labelled examples for demonstration; labels
remain hidden from the scoring and policy logic until the replay completes. This is
an accelerated replay of anonymized historical data, not live turbine telemetry.
Use it to demonstrate system behavior, not to tune or replace the controlled RQ1
evaluation.

Run all focused tests with:

```powershell
python -m unittest discover -s tests
```
