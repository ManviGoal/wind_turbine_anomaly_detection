# RQ1 end-to-end run (Windows PowerShell)

This runs the four policies on an identical, chronological Farm A development stream:
static, fixed 30-day schedule, drift-triggered, and fault-aware/cost-aware. The policy
replay is deterministic and reads prepared Parquet files; Kafka is optional for checking
the transport/scorer path. Fault labels are used only by evaluation, never by a policy.
The evaluation is event-level and is not the official CARE score.

## 1. Environment and prepared data

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

Prepare each farm once (skip this if `data\prepared\<farm>\manifest.csv` is current):

```powershell
python -m wind_turbine_anomaly.prepare_care --farm-dir "data\Wind Farm A" --farm A
python -m wind_turbine_anomaly.prepare_care --farm-dir "data\Wind Farm B" --farm B
python -m wind_turbine_anomaly.prepare_care --farm-dir "data\Wind Farm C" --farm C
```

Check each manifest has the expected datasets and fault labels. Make the turbine-level
development/test split once; only Farm A has a development role:

```powershell
python -m wind_turbine_anomaly.split --farms A B C --dev-farms A
```

## 2. Fit per-dataset baselines

Run all three commands. The model artifacts include calibration statistics and the
training-range scale floor. Rerun these after updating the code, even if older model
files exist:

```powershell
python -m wind_turbine_anomaly.fit_baseline --farm A --farm-dir "data\Wind Farm A"
python -m wind_turbine_anomaly.fit_baseline --farm B --farm-dir "data\Wind Farm B"
python -m wind_turbine_anomaly.fit_baseline --farm C --farm-dir "data\Wind Farm C"
```

By default, the baseline fits on the first 60% of normal-operation training rows,
calibrates on the next 10%, then the policy simulator monitors the remaining training
rows and the prediction period across all turbine status types. Model fitting and
retraining use only normal-operation rows. Scoring service/downtime rows is necessary
for events such as dataset 10, whose labelled gearbox failure is entirely in downtime;
filtering those rows would omit its whole prediction event. This leaves a causal stream
long enough to compare retraining policies; the earlier 70%/30% split left almost no
stream before prediction.

## 3. Run and tune policies on Farm A development data

```powershell
python -m wind_turbine_anomaly.rq1_experiment --farm A --role dev --config configs\rq1_dev_candidate.json --out results\A\rq1_dev_candidate_60_4_6
```

This writes the complete four-policy candidate run, including its exact config snapshot,
to `results\A\rq1_dev_candidate_60_4_6\`. The tracked candidate config is
`configs\rq1_dev_candidate.json`. The separate root-level
`results\A\rq1_dev_*.csv` files currently correspond to a 30-day / guard-5 / veto-5
rerun; do not treat them as the candidate results. All data and result files remain
local and excluded from Git.

The candidate was selected after examining four Farm A development settings, so this is
an exploratory choice, not independent validation. On 60-day lookback, changing the
veto threshold from 4 to 6 retained 5/6 detections and 17 false alarms, with 11
successful retrains from 16 attempts and 70.4 fit seconds in the single-factor run.
Five vetoes aligned with labelled periods as 2 pre-fault, 1 during an event and 2 on
normal-labelled datasets. The complete four-policy rerun reproduced these counts with
71.3 measured fit seconds. These are label-window alignments, not proof the vetoed
windows were faulty.

Default operational rules:

- Fixed schedule: retrain every 30 days.
- Drift-triggered: retrain when normalized input or residual drift reaches the
  configurable `drift_trigger_threshold` (default 1.5), with a 7-day minimum interval;
  it has no fault guard or retrain budget.
- Proposed policy: require drift severity of at least 1.5, no active residual fault
  guard (residual z >= `fault_guard_z`, candidate value 4, blocking for 7 days), a
  7-day minimum interval, and no more than 12 retrains per dataset per rolling year.
  The independent calibration veto threshold is `calibration_veto_z=6` for the
  candidate (default 5). The severity gate and annual budget are the explicit
  cost-aware decision proxy.
- Drift and guard calculations use normal-operation rows only; a daily batch needs at
  least 72 such rows or the policy decision is deferred. Normal residuals from skipped
  days are omitted, so the next eligible day's decision rolling window resumes from the
  previous tail across the gap.
- All retraining policies use the configured lookback of normal-operation rows (60 days
  for the Farm A development candidate) and use 70% of that buffer for
  fitting and the trailing 30% for recalibration. Retrain
  count, rows used, and measured fit time are reported as cost measures. Calibration
  segments are scored against the active model and its existing calibration scale. If
  that prior-model residual reaches `calibration_veto_z`, the proposed policy vetoes the
  model swap. The candidate's own calibration z-score is retained in the log for
  diagnosis but does not drive the veto, since it can normalize away a developing
  fault. The naive and fixed-schedule policies log the prior-model signal without
  applying the veto, allowing guard misses to be counted. Labels are never used.
- An alarm requires 36 contiguous scored source rows above threshold (six hours at
  10-minute sampling). Event and false-alarm metrics are reported both including all
  statuses and excluding status 4 only; status 3 service rows remain included. The
  result files identify this filter as `status 4 excluded; status 3 service retained`.

The development comparison across both 30- and 60-day lookbacks and the per-event
detection matrix are summarized in the README. At 60 days, the proposed candidate
detects 5/6 with downtime and 0/6 without it; fixed schedule alone detects event 10.
Do not claim early warning from the proposed policy's downtime-only detections. The
Wilson 95% interval for 5/6 is 0.44–0.97 and overlaps other policies' intervals; this
small development sample does not establish superiority.

## 4. Held-out evaluation (pending)

The held-out runs are planned for January and have not yet been performed. Once
approved, run each farm exactly once with the same tracked development candidate:

```powershell
python -m wind_turbine_anomaly.rq1_experiment --farm A --role test --config configs\rq1_dev_candidate.json
python -m wind_turbine_anomaly.rq1_experiment --farm B --role test --config configs\rq1_dev_candidate.json
python -m wind_turbine_anomaly.rq1_experiment --farm C --role test --config configs\rq1_dev_candidate.json
```

Each run writes role-specific outputs under `results\<farm>\`:

- `rq1_<role>_summary.csv`: detection rate and Wilson CI, lead time, false alarms per
  turbine-month, and retraining cost, with alarm metrics both including and excluding
  downtime rows.
- `rq1_<role>_per_dataset.csv`: event-level results with turbine, role, and fault type.
- `scores_rq1_<role>_<policy>.csv`: chronological policy scores and active threshold.
- `rq1_<role>_retraining_log.csv` and `rq1_<role>_decision_log.csv`: retrain costs,
  calibration warnings, and daily drift/guard decisions.
- `rq1_config_<role>.json`: exact settings used.

The runner stops with an error if a selected dataset has no prediction-period scores.
That check matters: an earlier partial `scores_static.csv` in this workspace contains
only `train` rows and therefore cannot be used as a completed evaluation.

## Optional: Kafka transport smoke test

Policy comparison does not require Kafka. To verify the existing static Kafka route,
start Docker Compose and create a fresh topic:

```powershell
docker compose up -d
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic scada.farmA
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic scada.farmA --partitions 6 --replication-factor 1
```

In two PowerShell windows, start the consumer first and then replay the data:

```powershell
python -m wind_turbine_anomaly.score_stream --farm A --source kafka
```

```powershell
python -m wind_turbine_anomaly.kafka_replay --farm A --all --speed 0
```

Use the Parquet-based `rq1_experiment.py` results for the policy comparison; the Kafka
consumer path is currently a separate transport/scoring check and now scores every
status row as well.

## Interactive three-farm replay dashboard

With all three farms prepared and their baseline models fitted, activate the project's
virtual environment from the project root. If you have not installed the package into
that environment yet, run `python -m pip install -e .`, then launch:

```powershell
python -m streamlit run src\wind_turbine_anomaly\dashboard.py
```

Open the local URL printed by Streamlit. Select one dataset from each farm, choose a
policy, set the simulated-day pause, and start the replay. The dashboard shows
per-farm score/threshold charts, status mix, policy action, model version, and
retraining start/completion with rows used and fit duration. Fault labels are revealed
only after each replay finishes. Outputs are saved under
`results\demo_runs\<run-id>\`.

The app runs a deterministic accelerated replay of anonymized historical data; it is
not connected to live turbine telemetry. Its purpose is to visualize policy execution,
not to tune settings or replace the formal RQ1 evaluation.
