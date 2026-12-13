"""Replay prepared CARE datasets into Kafka as a live stream.

Each dataset is one stream (key = dataset_id, so one partition keeps its order).
Streams are replayed concurrently. Ground-truth labels are NOT sent.

Examples:
  python -m wind_turbine_anomaly.kafka_replay --farm A --datasets 68 22 25 --speed 6000
  python -m wind_turbine_anomaly.kafka_replay --all --speed 0 --max-rows 5000
  python -m wind_turbine_anomaly.kafka_replay --datasets 68 --speed 600 --topic scada.farmA --bootstrap localhost:9092

--speed N : simulated seconds per wall-clock second (0 = no throttling).
"""
import argparse, json, threading, time
from pathlib import Path
import pandas as pd
from confluent_kafka import Producer


def stream(df, p, topic, speed, max_rows, stats):
    step = 600.0  # 10-minute data
    delay = step / speed if speed > 0 else 0.0
    feats = [c for c in df.columns if c.endswith("_avg")]
    n = len(df) if not max_rows else min(len(df), max_rows)
    t_next = time.perf_counter()
    for i in range(n):
        r = df.iloc[i]
        msg = {
            "farm": r.farm, "dataset_id": int(r.dataset_id), "row": i, "ts": r.ts.isoformat(),
            "split": r.split, "status": int(r.status), "is_normal_op": bool(r.is_normal_op),
            "x": {c: (None if pd.isna(r[c]) else float(r[c])) for c in feats},
        }
        while True:
            try:
                p.produce(topic, key=str(msg["dataset_id"]), value=json.dumps(msg)); break
            except BufferError:
                p.poll(0.5)
        p.poll(0)
        stats[msg["dataset_id"]] = i + 1
        if delay:
            t_next += delay
            s = t_next - time.perf_counter()
            if s > 0:
                time.sleep(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default="A", help="A, B or C")
    ap.add_argument("--prepared", default=None, type=Path, help="default: data/prepared/<farm>")
    ap.add_argument("--datasets", nargs="*", type=int, default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--topic", default=None, help="default: scada.farm<farm>")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--speed", type=float, default=6000)
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    a.prepared = a.prepared or Path("data/prepared") / a.farm
    a.topic = a.topic or f"scada.farm{a.farm}"

    ids = sorted(int(f.stem) for f in a.prepared.glob("*.parquet")) if a.all else a.datasets
    if not ids:
        raise SystemExit("give --datasets ... or --all")
    p = Producer({"bootstrap.servers": a.bootstrap, "linger.ms": 20, "compression.type": "lz4"})
    stats, threads = {}, []
    for i in ids:
        df = pd.read_parquet(a.prepared / f"{i}.parquet")
        t = threading.Thread(target=stream, args=(df, p, a.topic, a.speed, a.max_rows, stats), daemon=True)
        t.start(); threads.append(t)
    while any(t.is_alive() for t in threads):
        time.sleep(5)
        print("sent:", dict(sorted(stats.items())), flush=True)
    p.flush()
    print("done", sum(stats.values()), "messages")


if __name__ == "__main__":
    main()
