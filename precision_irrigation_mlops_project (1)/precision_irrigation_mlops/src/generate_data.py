"""Deterministic synthetic irrigation dataset generator."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

COLS = ["field_area", "soil_moisture", "forecast_temperature",
        "forecast_rainfall", "wind_speed", "crop_stage",
        "irrigation_efficiency", "sandy_soil"]
RANGES = [(0.5, 5.0), (10, 45), (20, 44), (0, 35),
          (0, 30), (1, 5), (45, 95), (0, 1)]

def generate(n: int, seed: int, dry_spell: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, 1, size=(n, 8))
    if dry_spell:
        z[:, 1] = rng.uniform(0, 0.75, n)  # lower soil moisture
        z[:, 2] = rng.uniform(0.25, 1, n)  # higher temperature
        z[:, 3] = rng.uniform(0, 0.75, n)  # lower rainfall
        z[:, 4] = rng.uniform(0.25, 1, n)  # higher wind
    # Binary feature is Bernoulli(0.5), independent of other draws.
    z[:, 7] = rng.binomial(1, 0.5, n)
    X = np.empty_like(z, dtype=float)
    for j, (lo, hi) in enumerate(RANGES):
        X[:, j] = lo + z[:, j] * (hi - lo)
    X[:, 5] = np.clip(np.rint(X[:, 5]), 1, 5)  # integer crop-stage count
    X[:, 7] = z[:, 7].astype(int)
    # Recompute normalized values after integer/binary mapping.
    zn = np.empty_like(X)
    for j, (lo, hi) in enumerate(RANGES):
        zn[:, j] = (X[:, j] - lo) / (hi - lo)
    a, b, c, d, e, f, g, h = [zn[:, j] for j in range(8)]
    mean = 10 + (0.5 + 4.5*a) * (
        12 + 20*(1-b) + 18*c + 10*e + 15*f + 12*h - 20*d
    ) / (0.45 + 0.5*g)
    y = np.maximum(0, mean + rng.normal(0, 12, n))
    df = pd.DataFrame(X, columns=COLS)
    df.insert(0, "record_id", [f"{'V2' if dry_spell else 'V1'}_{i+1:04d}" for i in range(n)])
    df["water_requirement_m3"] = y
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    generate(800, 42, False).to_csv(out/"v1.csv", index=False)
    generate(400, 43, True).to_csv(out/"v2.csv", index=False)
    print("Generated V1 (800) and V2 (400).")
if __name__ == "__main__":
    main()
