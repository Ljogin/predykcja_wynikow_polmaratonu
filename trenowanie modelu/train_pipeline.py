"""
Train pipeline (can be run as a script).

This script mirrors the notebook and is convenient for CI/CD.
"""
import json
import os
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from spaces_io import get_spaces_config_from_env, download_file, upload_file, _key, get_s3_client
from ml_utils import time_str_to_seconds

from dotenv import load_dotenv
load_dotenv(override=True)

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

DATA_KEYS = [
    "halfmarathon_wroclaw_2023__final.csv",
    "halfmarathon_wroclaw_2024__final.csv",
]

def load_data_from_spaces():
    cfg = get_spaces_config_from_env()
    local_paths = []
    for key in DATA_KEYS:
        local_path = ARTIFACTS_DIR / Path(key).name
        print("Trying:", key, "=>", _key(cfg, key))
        download_file(cfg, key=key, local_path=str(local_path))
        local_paths.append(local_path)

    dfs = []
    for p in local_paths:
        df = pd.read_csv(p, sep=";")
        # infer year from filename (2023/2024)
        year = 2023 if "2023" in p.name else 2024
        df["event_year"] = year
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # keep only columns we need
    keep = ["Płeć", "Rocznik", "5 km Czas", "Czas", "event_year"]
    df = df[keep].copy()

    df["time_5k_sec"] = df["5 km Czas"].apply(time_str_to_seconds)
    df["finish_sec"] = df["Czas"].apply(time_str_to_seconds)

    # age = event_year - birth_year (Rocznik)
    df["birth_year"] = pd.to_numeric(df["Rocznik"], errors="coerce")
    df["age"] = df["event_year"] - df["birth_year"]

    # basic sanity filters
    df = df.dropna(subset=["Płeć", "age", "time_5k_sec", "finish_sec"])
    df = df[(df["age"] >= 10) & (df["age"] <= 90)]
    df = df[(df["time_5k_sec"] >= 12 * 60) & (df["time_5k_sec"] <= 60 * 60)]  # 5k 12m..60m
    df = df[(df["finish_sec"] >= 60 * 60) & (df["finish_sec"] <= 5 * 60 * 60)]  # 1h..5h

    # normalize sex values
    df["sex"] = df["Płeć"].astype(str).str.upper().str.strip()
    df["sex"] = df["sex"].replace({"K": "F", "F": "F", "M": "M"})

    return df[["sex", "age", "time_5k_sec", "finish_sec"]]


def train(df: pd.DataFrame):
    X = df[["sex", "age", "time_5k_sec"]]
    y = df["finish_sec"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical = ["sex"]
    numeric = ["age", "time_5k_sec"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", Pipeline([("scaler", StandardScaler())]), numeric),
        ]
    )

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        random_state=42,
        max_depth=6,
        learning_rate=0.08,
        max_iter=400,
    )

    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    metrics = {"mae_sec": mae, "rmse_sec": rmse, "n_train": int(len(X_train)), "n_test": int(len(X_test))}
    return pipe, metrics


def save_artifacts(pipe, metrics):
    model_path = ARTIFACTS_DIR / "model.joblib"
    meta_path = ARTIFACTS_DIR / "metadata.json"

    joblib.dump(pipe, model_path)

    metadata = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "features": ["sex", "age", "time_5k_sec"],
        "target": "finish_sec",
        "metrics": metrics,
        "data_keys": DATA_KEYS,
        "sklearn_version": __import__("sklearn").__version__,
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return model_path, meta_path


def upload_artifacts_to_spaces(model_path: Path, meta_path: Path):
    cfg = get_spaces_config_from_env()
    upload_file(cfg, local_path=str(model_path), key="models/latest/model.joblib")
    upload_file(cfg, local_path=str(meta_path), key="models/latest/metadata.json")


def main():
    cfg = get_spaces_config_from_env()
    client = get_s3_client(cfg)
    resp = client.list_objects_v2(Bucket=cfg.bucket, Prefix=cfg.prefix, MaxKeys=200)
    keys = [o["Key"] for o in resp.get("Contents", [])]
    print("Objects in bucket (first 50):")
    print("\n".join(keys[:50]))

    df_raw = load_data_from_spaces()
    df = clean(df_raw)

    pipe, metrics = train(df)
    model_path, meta_path = save_artifacts(pipe, metrics)
    upload_artifacts_to_spaces(model_path, meta_path)

    print("✅ Done")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
