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
events). It is development data, not held-out test performance. The latest root-level
`results\A\rq1_dev_*.csv` files and `results\A\rq1_config_dev.json` are the separate
30-day / guard-5 / veto-5 rerun (37 retrains from 48 attempts, 11 vetoes); they are not
the selected candidate comparison. The four single-factor comparisons below support
carrying 60-day / guard-4 / veto-6 forward as the development candidate. The config is
tracked at [configs/rq1_dev_candidate.json](./configs/rq1_dev_candidate.json), and a
full candidate run is stored locally under
`results\A\rq1_dev_candidate_60_4_6\`. Results folders remain excluded from Git.

| Lookback / guard / veto | Proposed detected with downtime | Proposed detected without downtime | False alarms / turbine-month | Successful retrains / attempts | Fit time (s) | Vetoes: pre-fault / during / normal-labelled | Fault-related share |
|---|---:|---:|---:|---:|---:|---:|---:|
| 60 / 4 / 4 | 5/6 | 0/6 | 4.03 | 5 / 19 | 86.4 | 4 / 1 / 9 | 36% |
| 60 / 5 / 4 | 5/6 | 0/6 | 4.03 | 5 / 57 | 230.8 | 25 / 3 / 24 | 54% |
| **60 / 4 / 6 candidate** | **5/6** | **0/6** | **4.03** | **11 / 16** | **70.4** | **2 / 1 / 2** | **60%** |
| 30 / 4 / 4 | 5/6 | 0/6 | 4.27 | 11 / 14 | 81.5 | 1 / 0 / 2 | 33% |

These are the four single-factor comparison runs. A separate full four-policy rerun
with the 60/4/6 candidate reproduced its detection, false-alarm and retrain counts;
measured proposed-policy fit time was 71.3 seconds rather than 70.4 seconds, a small
runtime variation.

Fault-related means the veto fell before or within a labelled fault window. These
alignments are suggestive, not evidence that a vetoed window was faulty. Only 6 of 13
datasets are fault-labelled (46%), so the candidate's 60% fault-related share is close
to that dataset-level base rate; the veto counts are small and multiple vetoes within
one dataset are not independent. The candidate was selected after inspecting these four
development runs, so its apparent advantage is exploratory and may be optimistic. Its
lower fit time and larger fault-related share are not proof of separation.

For context, the four policies were also compared at both lookbacks. The 60-day column
uses the candidate veto-6 result; the veto threshold does not affect the other policies.
Detection without downtime excludes status 4 only and retains service rows (status 3).

| Policy | 30-day detection with / without downtime | 30-day false alarms / turbine-month | 30-day retrains | 60-day detection with / without downtime | 60-day false alarms / turbine-month | 60-day retrains |
|---|---:|---:|---:|---:|---:|---:|
| Static | 3/6 / 0/6 | 4.03 | 0 | 3/6 / 0/6 | 4.03 | 0 |
| Fixed schedule | 5/6 / 1/6 | 5.46 | 43 | 4/6 / 1/6 | 4.03 | 43 |
| Drift-triggered | 5/6 / 1/6 | 6.17 | 112 | 2/6 / 1/6 | 3.09 | 82 |
| Proposed | 5/6 / 0/6 | 4.27 | 11 | 5/6 / 0/6 | 4.03 | 11 |

The per-event matrix is reported below; `D` means detection only when downtime rows
are included, while `N` means detection remains after excluding status 4. The proposed
policy detects 0/6 without downtime. Fixed schedule alone detects event 10 (gearbox
failure) at the 60-day lookback; the proposed policy does not. Its additional detections
over static (events 45 and 84) are on downtime rows, so normal-operation early-warning
benefit has not been demonstrated.

| Event | Fault | Static | Fixed schedule | Drift-triggered | Proposed 60-day candidate |
|---:|---|:---:|:---:|:---:|:---:|
| 10 | Gearbox failure | — | D | — | — |
| 40 | Generator bearing failure | D | N | N | D |
| 42 | Hydraulic group | D | — | — | D |
| 45 | Hydraulic group | — | D | D | D |
| 68 | Transformer failure | D | — | — | D |
| 84 | Hydraulic group | — | D | — | D |

The Wilson 95% interval for 5/6 is 0.44–0.97; the small Farm A development sample
does not establish policy superiority. Status-4-excluded detection is a primary
early-warning metric and remains 0/6 for the proposed policy. Held-out Farm A test,
Farm B and Farm C runs have not been performed; they are pending the planned January
evaluation and must use the same candidate config once each.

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

# Evaluate the selected development candidate
python -m wind_turbine_anomaly.rq1_experiment --farm A --role dev --config configs\rq1_dev_candidate.json --out results\A\rq1_dev_candidate_60_4_6
```

The root-level development CSVs may represent a different local run; use the candidate
output folder for the 60/4/6 report. Do not tune against held-out results. Held-out runs
are pending and should be performed once per farm with the candidate:

```powershell
python -m wind_turbine_anomaly.rq1_experiment --farm A --role test --config configs\rq1_dev_candidate.json
python -m wind_turbine_anomaly.rq1_experiment --farm B --role test --config configs\rq1_dev_candidate.json
python -m wind_turbine_anomaly.rq1_experiment --farm C --role test --config configs\rq1_dev_candidate.json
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
