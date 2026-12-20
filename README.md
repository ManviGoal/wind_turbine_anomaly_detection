# CARE To Compare: streaming wind-turbine anomaly detection

This project evaluates RQ1 for the dissertation **“Adaptive Retraining for Streaming
Wind Turbine Anomaly Detection”** using average signals from the CARE To Compare dataset.
It fits per-dataset gradient-boosted normal-behaviour models, monitors rolling residuals,
and compares four retraining policies:

1. **Static** — keep the initial model.
2. **Fixed schedule** — retrain every 30 days.
3. **Drift-triggered** — retrain when normalized input or residual drift reaches 1.5,
   with a 7-day minimum interval.
4. **Fault-aware/cost-aware (proposed)** — require drift severity of at least 1.5, no
   active residual fault guard, a 7-day minimum interval, and available budget within
   the limit of 12 retrains per dataset per rolling year.

The thresholds and cost budget are starting settings to tune on Farm A development data,
not established optima. The policy decision log records daily input/residual drift,
guard state, and action. Retraining cost is reported as retrain count, rows used, and
measured fit time.

## Dataset attribution

This project uses the **Wind Turbine SCADA Data For Early Fault Detection** dataset by
Christian Gück and Cyriana Roelofs, published on Zenodo:
[record 15846963](https://doi.org/10.5281/zenodo.15846963). The dataset is licensed
under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
Please retain this attribution and the license when redistributing the dataset or
adaptations. The source data is not included in this repository. Cite the accompanying
paper, [“CARE to Compare: A real-world dataset for anomaly detection in wind turbine
data”](https://doi.org/10.3390/data9120138), when referring to the dataset.
The project source code is licensed separately under the MIT License; see
[LICENSE](./LICENSE).

## Data flow and evaluation

The policy experiment reads prepared Parquet files in chronological daily batches. Each
policy sees the same data, making the replay deterministic and independent of Kafka
availability. Event labels are not part of policy decisions; they are used only during
evaluation. All statuses are scored for alarm evaluation, but input/residual drift and
fault-guard decisions use normal-operation rows only. A day needs at least 72 normal
rows for policy decisions; shorter days are logged as `insufficient_daily_rows`.
Input drift is the average of the three largest feature-wise standardized shifts rather
than a maximum across all non-constant features. Near-constant target sensors are
excluded, and standard-deviation floors are 1% of the corresponding sensor's
fitting-data range.
When a day falls below the row minimum, its normal residuals are skipped by the
decision rolling window; the next eligible day continues from the prior tail across
that gap rather than imputing or carrying those rows.

Initial models fit on the first 60% of normal-operation training rows and calibrate on
the next 10%. Policies then score all status rows in the remaining training stream and
prediction period, including service and downtime; otherwise labelled failures that
occur entirely during downtime would be excluded from detection evaluation. Adaptive
retraining uses the configured lookback of normal-operation rows (30 days by default);
70% is used for fitting and the remaining 30% for recalibration by default. The frozen
Farm A development settings below use a 60-day lookback. Alarms require 36 contiguous
10-minute scored source rows above threshold.

Reported metrics include event-level detection rate with Wilson 95% confidence
intervals, lead time, false alarms per turbine-month, and retraining cost. Alarm metrics
are reported both including and excluding downtime rows. The latter excludes status 4
only; status 3 service rows remain included. The output names this filter explicitly.
These are simplified research metrics, **not** the official CARE score.

For the fault-aware/cost-aware policy, the candidate window is scored against the
active (prior) model and its existing calibration scale. If that prior-model residual
z-score reaches `calibration_veto_z`, the candidate is rejected and the active model
remains in place. This threshold is independent of the daily guard threshold
(`fault_guard_z`); both default to 5.0. The candidate's own calibration z-score is also
logged for diagnosis, but is not used as the veto because its own calibration can
normalize away a developing fault. The drift-triggered and fixed-schedule policies do
not apply this veto, so the retraining log can quantify guard misses for those
comparisons.

### Farm A development results

The following snapshot uses the 13 Farm A development datasets (6 labelled fault
events). It is development data, not held-out test performance. Results excluding
downtime can miss faults that occur during downtime. The current single-factor baseline
config is `lookback_days=60`, `fault_guard_z=4.0`, `calibration_veto_z=4.0`,
`cost_gate=1.5`, and `retrain_fit_frac=0.7` (30% calibration). It is saved locally in
`results\A\rq1_config_dev.json`; results/config files remain excluded from Git. The
final held-out config remains pending review of the single-factor and veto-timing logs.

| Policy | Detected with downtime | Detected without downtime | False alarms / turbine-month with downtime | False alarms / turbine-month without downtime |
|---|---:|---:|---:|---:|
| Static | 3/6 (50.0%) | 0/6 (0.0%) | 4.03 | 4.27 |
| Fixed schedule | 4/6 (66.7%) | 1/6 (16.7%) | 4.03 | 4.27 |
| Drift-triggered | 2/6 (33.3%) | 1/6 (16.7%) | 3.09 | 3.26 |
| Proposed, tuned | 5/6 (83.3%) | 0/6 (0.0%) | 4.03 | 4.27 |

| Policy | Successful retrains | Retrain attempts | Normal rows used | Fit time (s) |
|---|---:|---:|---:|---:|
| Static | 0 | 0 | 0 | 0 |
| Fixed schedule | 43 | 43 | 339,102 | 199.0 |
| Drift-triggered | 82 | 82 | 650,042 | 378.3 |
| Proposed, tuned | 5 | 19 | 156,464 | 86.4 |

The proposed policy matches the static and fixed-schedule false-alarm counts (17), but
has four more false alarms than drift-triggered (13), which used 82 successful retrains.
The proposed policy's 5/6 detection rate has a Wilson 95% interval of 0.44–0.97; the
static policy's 3/6 interval is 0.19–0.81. These intervals overlap, so the small
development sample does not establish superiority. The proposed policy detects 0/6 when
status 4 downtime rows are excluded.

The development-only sensitivity sweep covered 27 combinations of lookback (30/60/90
days), guard (4/5/6), and cost gate (1.0/1.5/2.0), plus longer-calibration-share checks.
The selected settings balance false alarms and retraining costs; they were not chosen
by maximizing event detections. Of the proposed policy's 19 retrain attempts, 14 were
vetoed after the prior model's calibration residual crossed the guard. Four veto
windows preceded a labelled fault window, one overlapped a labelled event, and nine
were on normal-labelled datasets. These windows are suspicious, not confirmed faults.
A paired 40% calibration check at the selected settings also detected 5/6, with 18
false alarms and 6 successful retrains, versus 17 false alarms and 5 retrains with the
30% calibration share. Sweep outputs are local under
`results\A\rq1_dev_sensitivity_full\`. None of the settings is validated on held-out data.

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

# Rerun after upgrading this code; old model artifacts use the previous score scaling.
python -m wind_turbine_anomaly.fit_baseline --farm A --farm-dir "data\Wind Farm A"
python -m wind_turbine_anomaly.fit_baseline --farm B --farm-dir "data\Wind Farm B"
python -m wind_turbine_anomaly.fit_baseline --farm C --farm-dir "data\Wind Farm C"

# Tune on Farm A development data first
python -m wind_turbine_anomaly.rq1_experiment --farm A --role dev
```

Review `results\A\rq1_dev_summary.csv`. The current Farm A comparison config is saved in
`results\A\rq1_config_dev.json`; it is not yet the final held-out config. Since
`results\` is local-only, recreate the selected values in that file on a fresh clone
after finalizing development tuning:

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
data\                     Local source data, prepared datasets, and splits (not committed)
models\                   Local per-dataset fitted models (not committed)
results\                  Local scores, metrics, and policy logs (not committed)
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
