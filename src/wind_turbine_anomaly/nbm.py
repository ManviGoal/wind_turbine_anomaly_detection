"""Shared helpers: target-sensor selection from feature_description.csv."""
import re
import pandas as pd

SKIP = re.compile(r"ambient|outdoor|outside|external", re.I)
COMP = ["transformer", "gearbox", "generator", "bearing", "hydraulic", "oil", "winding",
        "stator", "converter", "inverter", "rotor", "cooling", "hub", "nacelle"]


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        head = f.readline()
    return pd.read_csv(p, sep=max(",;\t|", key=head.count), low_memory=False)


def pick_targets(farm_dir, columns, max_targets):
    """Temperature sensors (excluding ambient/outdoor), ranked by component keyword."""
    fd_files = sorted(farm_dir.rglob("feature_desc*.csv")) if farm_dir else []
    if not fd_files:
        raise SystemExit("feature_description.csv not found: pass --farm-dir or --targets")
    fd = read_csv(fd_files[0])
    cname = next((c for c in fd.columns if "name" in c.lower()), fd.columns[0])
    cdesc = next(c for c in fd.columns if "desc" in c.lower())
    fd = fd[fd[cdesc].astype(str).str.contains("temperature", case=False, na=False)]
    fd = fd[~fd[cdesc].astype(str).str.contains(SKIP)]
    out = []
    for _, r in fd.iterrows():
        n = str(r[cname]).strip()
        col = n if n in columns else f"{n}_avg"
        if col in columns and col not in [o[1] for o in out]:
            d = str(r[cdesc]).lower()
            rank = next((i for i, k in enumerate(COMP) if k in d), len(COMP))
            out.append((rank, col, r[cdesc]))
    out.sort(key=lambda t: t[0])
    return [(c, d) for _, c, d in out[:max_targets]]
