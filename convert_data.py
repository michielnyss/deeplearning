"""Convert the pickled seismic DataFrames in data/ to numpy arrays.

For each data/<name>.csv (actually a pandas pickle) writes:
  data/<name>_X.npy  float32, shape (n_traces, 3, 6000)  -- E, N, Z channels
  data/<name>_y.npy  int,     shape (n_traces, 5)        -- source_magnitude_label

Files that already have both .npy outputs are skipped; unreadable files are reported and skipped.
Run: .venv\\Scripts\\python convert_data.py
"""
import gc
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
CHANNELS = ["E_channel", "N_channel", "Z_channel"]
NAMES = ["df_noise_train", "df_noise_test", "df_train", "df_test"]


def to_numpy(df):
    X = np.stack([np.stack(df[c].to_numpy()) for c in CHANNELS], axis=1)
    y = np.stack(df["source_magnitude_label"].to_numpy())
    return X, y


for name in NAMES:
    out_X, out_y = DATA / f"{name}_X.npy", DATA / f"{name}_y.npy"
    if out_X.exists() and out_y.exists():
        print(f"{name}: already converted")
        continue
    try:
        df = pd.read_pickle(DATA / f"{name}.csv")
    except OSError as e:
        print(f"{name}: could not read ({e})")
        continue
    X, y = to_numpy(df)
    del df
    gc.collect()
    np.save(out_X, X)
    np.save(out_y, y)
    print(f"{name}: X {X.shape} {X.dtype}, y {y.shape}")
    del X, y
    gc.collect()
