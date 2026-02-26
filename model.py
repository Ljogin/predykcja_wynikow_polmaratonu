import json
import os
from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd
import joblib

from spaces_io import get_spaces_config_from_env, download_file
from ml_utils import time_str_to_seconds


ARTIFACTS_DIR = Path("artifacts")
MODEL_LOCAL = ARTIFACTS_DIR / "model.joblib"
META_LOCAL = ARTIFACTS_DIR / "metadata.json"

MODEL_KEY = os.getenv("MODEL_KEY", "models/latest/model.joblib")
META_KEY = os.getenv("META_KEY", "models/latest/metadata.json")


def ensure_model_local() -> Tuple[Path, Optional[Dict]]:
    """
    Ensure model exists locally. If not, try to download from Spaces.
    Returns (model_path, metadata_dict_or_none)
    """
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    meta = None

    if not MODEL_LOCAL.exists():
        cfg = get_spaces_config_from_env()
        download_file(cfg, key=MODEL_KEY, local_path=str(MODEL_LOCAL))

    if not META_LOCAL.exists():
        try:
            cfg = get_spaces_config_from_env()
            download_file(cfg, key=META_KEY, local_path=str(META_LOCAL))
        except Exception:
            pass

    if META_LOCAL.exists():
        try:
            meta = json.loads(META_LOCAL.read_text(encoding="utf-8"))
        except Exception:
            meta = None

    return MODEL_LOCAL, meta


def load_model():
    model_path, _ = ensure_model_local()
    return joblib.load(model_path)


def predict_finish_seconds(model, sex: str, age: int, time_5k: str) -> float:
    t5 = time_str_to_seconds(time_5k)
    if t5 is None:
        raise ValueError("Invalid 5km time format. Use HH:MM:SS.")

    X = pd.DataFrame([{
        "sex": sex,
        "age": age,
        "time_5k_sec": t5,
    }])

    return float(model.predict(X)[0])