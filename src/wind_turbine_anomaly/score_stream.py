"""Consume the replayed stream, score each row with the frozen baseline, write scores.

  python -m wind_turbine_anomaly.score_stream --farm A --source kafka
  python -m wind_turbine_anomaly.score_stream --farm A --source parquet

Scoring is micro-batched. Per dataset the state is just the last (window-1) residual rows,
so the stream keeps constant memory. All status rows are scored; model fitting and
retraining continue to use normal-operation rows only.
"""
import argparse, json, time, uuid, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib

warnings.filterwarnings("ignore")


class Scorer:
    def __init__(self, models_dir, datasets=None):
        self.b = {int(p.stem): joblib.load(p) for p in sorted(models_dir.glob("*.joblib"))
                  if not datasets or int(p.stem) in datasets}
        self.tail, self.last, self.out = {}, {}, []

    def process(self, batch):
        for ds, g in batch.groupby("dataset_id"):
            b = self.b.get(int(ds))
            if b is None:
                continue
            g = g.sort_values("row")
            g = g[g.row > self.last.get(ds, -1)]
            if g.empty:
                continue
            self.last[ds] = int(g.row.max())
            res = pd.DataFrame({t: g[t].to_numpy() - b["models"][t].predict(g[b["feats"][t]])
                                for t in b["targets"]})
            tail = self.tail.get(ds)
            full = pd.concat([tail, res]) if tail is not None else res
            w = b["window"]
            roll = full.rolling(w, min_periods=w // 2).mean().iloc[len(full) - len(res):]
            z = pd.DataFrame({t: (roll[t] - b["mu"][t]).abs() / b["sd"][t] for t in b["targets"]})
            self.tail[ds] = full.iloc[-(w - 1):]
            zz = z.fillna(-1).to_numpy()
            self.out.append(pd.DataFrame({
                "dataset_id": int(ds), "row": g.row.to_numpy(), "ts": g.ts.to_numpy(),
                "split": g.split.to_numpy(), "status": g.status.to_numpy(),
                "is_normal_op": g.is_normal_op.to_numpy(), "score": zz.max(axis=1),
                "top_sensor": np.array(b["targets"])[zz.argmax(axis=1)], "thr": b["thr"]}))


def kafka_batches(a, wanted):
    from confluent_kafka import Consumer
    c = Consumer({"bootstrap.servers": a.bootstrap, "group.id": f"score-{uuid.uuid4().hex[:8]}",
                  "auto.offset.reset": "earliest", "enable.auto.commit": False})
    c.subscribe([a.topic])
    got, last = False, time.time()
    while True:
        msgs = c.consume(num_messages=a.batch, timeout=2.0)
        rows = []
        for m in msgs:
            if m.error():
                continue
            v = json.loads(m.value())
            if wanted and v["dataset_id"] not in wanted:
                continue
            x = v.pop("x")
            rows.append({**v, **x})
        if rows:
            got, last = True, time.time()
            yield pd.DataFrame(rows).assign(ts=lambda d: pd.to_datetime(d.ts))
        elif time.time() - last > a.idle_sec and (got or time.time() - last > 5 * a.idle_sec):
            break
    c.close()


def parquet_batches(a, wanted):
    for f in sorted(a.prepared.glob("*.parquet"), key=lambda p: int(p.stem)):
        if wanted and int(f.stem) not in wanted:
            continue
        df = pd.read_parquet(f).reset_index(drop=True)
        df["row"] = np.arange(len(df))
        for i in range(0, len(df), a.batch):
            yield df.iloc[i:i + a.batch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default="A")
    ap.add_argument("--source", choices=["kafka", "parquet"], default="kafka")
    ap.add_argument("--models", type=Path)
    ap.add_argument("--prepared", type=Path)
    ap.add_argument("--topic")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--datasets", nargs="*", type=int, default=[])
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--idle-sec", type=float, default=20, help="stop after this long with no messages")
    ap.add_argument("--label", default="static")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.prepared = a.prepared or Path("data/prepared") / a.farm
    a.topic = a.topic or f"scada.farm{a.farm}"
    out = a.out or Path("results") / a.farm / f"scores_{a.label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    wanted = set(a.datasets)
    sc = Scorer(a.models or Path("models") / a.farm, wanted)
    src = kafka_batches if a.source == "kafka" else parquet_batches
    n = 0
    for batch in src(a, wanted):
        sc.process(batch)
        n += len(batch)
        print(f"consumed {n} rows", end="\r", flush=True)
    pd.concat(sc.out).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
