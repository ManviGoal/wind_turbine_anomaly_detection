"""Smoke test: read N messages from the topic and print a summary."""
import json, sys
from collections import Counter
from confluent_kafka import Consumer

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
topic = sys.argv[2] if len(sys.argv) > 2 else "scada.farmA"
c = Consumer({"bootstrap.servers": "localhost:9092", "group.id": "smoke",
              "auto.offset.reset": "earliest"})
c.subscribe([topic])
seen, per = 0, Counter()
while seen < n:
    m = c.poll(5)
    if m is None:
        print("no more messages"); break
    if m.error():
        print(m.error()); continue
    v = json.loads(m.value())
    per[v["dataset_id"]] += 1
    if seen < 2:
        print(m.partition(), m.offset(), v["ts"], v["split"], list(v["x"].items())[:3])
    seen += 1
print("per dataset:", dict(per)); c.close()
