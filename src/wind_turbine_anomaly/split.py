"""Fix the development / test split once, by turbine (asset), and save it.

Farm A: turbines (assets) are divided into dev and test, aiming for ~50% of fault events
in each and a similar mix of fault types. Farms B and C: everything is test.
Dev = tune policy settings. Test = report only; never tune on it.

  python -m wind_turbine_anomaly.split --farms A B C
"""
import argparse, itertools, random
from pathlib import Path
import pandas as pd


def best_assets(m, dev_frac, seed):
    assets = sorted(m.asset_id.dropna().unique())
    faults = m[m.event_label == "anomaly"]
    types = faults.event_description.value_counts()
    best, rng = None, random.Random(seed)
    combos = [c for r in range(1, len(assets)) for c in itertools.combinations(assets, r)]
    rng.shuffle(combos)
    for c in combos:
        dev = m[m.asset_id.isin(c)]
        f = dev[dev.event_label == "anomaly"]
        cost = abs(len(f) / len(faults) - dev_frac) * 3
        cost += abs(len(dev) / len(m) - dev_frac)
        for t, n in types.items():
            cost += abs((f.event_description == t).sum() / n - dev_frac) / len(types)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, c)
    return set(best[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farms", nargs="+", default=["A"])
    ap.add_argument("--dev-farms", nargs="*", default=["A"], help="farms that are split; others are all test")
    ap.add_argument("--prepared", default="data/prepared", type=Path)
    ap.add_argument("--out", default="data/splits/split.csv", type=Path)
    ap.add_argument("--dev-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    parts = []
    for f in a.farms:
        m = pd.read_csv(a.prepared / f / "manifest.csv")
        if f in a.dev_farms:
            if m.asset_id.isna().any():
                raise SystemExit("manifest has no asset_id; re-run prepare_care.py")
            dev = best_assets(m, a.dev_frac, a.seed)
            m["role"] = ["dev" if x in dev else "test" for x in m.asset_id]
        else:
            m["role"] = "test"
        parts.append(m[["farm", "dataset_id", "asset_id", "event_label", "event_description", "role"]])
    s = pd.concat(parts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(a.out, index=False)
    s["type"] = s.event_description.fillna("normal")
    print(s.groupby(["farm", "role", "type"]).size().unstack(fill_value=0).to_string())
    print("assets by role:\n", s.groupby(["farm", "role"]).asset_id.apply(lambda x: sorted(set(x))).to_string())
    print("saved", a.out)


if __name__ == "__main__":
    main()
