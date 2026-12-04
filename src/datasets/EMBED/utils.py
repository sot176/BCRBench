"""Shared helpers for the EMBED datasets (image loading, metadata lookup and survival targets)."""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pathlib import Path
from datetime import datetime
from typing import Union


def load_tabular_data(csv_file: Union[str, Path]) -> pd.DataFrame:
    """Read the EMBED metadata CSV and parse study_date_anon as a datetime."""
    data = pd.read_csv(csv_file, low_memory=False)
    data["study_date_anon"] = pd.to_datetime(data["study_date_anon"], format="%Y-%m-%d")
    return data

def pad_to_length(arr, pad_token, max_length):
    """Right-pad values to max_length with pad_token."""
    arr = arr[-max_length:]
    return  np.array( [pad_token]* (max_length - len(arr)) + arr)


def build_row_lookup(data: pd.DataFrame):
    """Map (patient_id, laterality, view, study_date) to its metadata row."""
    lookup = {}
    for _, row in data.iterrows():
        key = (
            str(row["patient_id"]),
            str(row["ImageLateralityFinal"]),
            str(row["view"]),
            row["study_date_anon"],
        )
        lookup[key] = row
    return lookup


def _exam_row_priority(row: pd.Series):
    """Rank CSV rows for selecting one representative row per exam.

    In EMBED, ``Time_to_Cancer_Years`` is only filled on the rows belonging to
    the breast that developed cancer.  A row carrying a time-to-cancer value
    therefore wins over a row with a missing value, and the earliest cancer
    wins when both breasts have one.  For cancer-free exams all values are
    missing, so prefer the historical R_CC lookup order.
    """
    raw_ttc = row.get("Time_to_Cancer_Years")
    try:
        ttc = None if pd.isna(raw_ttc) else float(raw_ttc)
        if ttc is not None and np.isnan(ttc):
            ttc = None
    except (TypeError, ValueError):
        ttc = None

    ttc_priority = (1, 0.0) if ttc is None else (0, ttc)
    laterality = row.get("ImageLateralityFinal", row.get("ImageLaterality"))
    view_key = (str(laterality).strip(), str(row.get("view")).strip())
    view_priority = {
        ("R", "CC"): 0,
        ("R", "MLO"): 1,
        ("L", "CC"): 2,
        ("L", "MLO"): 3,
    }.get(view_key, 4)
    return (*ttc_priority, view_priority)


def build_exam_row_lookup(data: pd.DataFrame):
    """Map ``(patient_id, study_date)`` to one row for the whole exam.

    This lookup aggregates all rows for the exam and picks the one carrying the
    earliest time-to-cancer (falling back to R_CC for cancer-free exams).
    """
    lookup = {}
    for _, row in data.iterrows():
        key = (str(row["patient_id"]), row["study_date_anon"])
        previous = lookup.get(key)
        if previous is None or _exam_row_priority(row) < _exam_row_priority(previous):
            lookup[key] = row
    return lookup


def load_image_tensor(path: Path) -> torch.Tensor:
    """Load a PNG image as a normalised [1, H, W] float tensor."""
    with Image.open(path) as img:
        arr = np.array(img)

    tensor = torch.from_numpy(arr).float() / 65535.0
    return tensor.unsqueeze(0)


def map_density(value) -> torch.Tensor:
    """Map a numeric density value to an integer id in {1..4} (-1 if invalid)."""
    value = -1 if pd.isna(value) else int(value)
    return torch.tensor(value if value in {1, 2, 3, 4} else -1, dtype=torch.long)


def map_cancer_type(value) -> torch.Tensor:
    """Map a cancer-type value to an integer id (-1 if invalid)."""
    value = -1 if pd.isna(value) else int(value)
    return torch.tensor(value if value in set(range(7)) else -1, dtype=torch.long)


def map_race(value, race_to_id) -> torch.Tensor:
    """Map a race description to its integer id via race_to_id."""
    race = value.strip() if isinstance(value, str) and value.strip() else "Unknown"
    return torch.tensor(race_to_id.get(race, race_to_id["Unknown"]), dtype=torch.long)


def clean_time_to_cancer(value) -> int:
    """Coerce time-to-cancer years to an int (0 and missing become 1 and 6)."""
    if pd.isna(value):
        return 6
    value = int(value)
    return 1 if value == 0 else value


def clean_followup_years(value) -> int:
    """Coerce follow-up years to an int (missing and 0 become 1)."""
    if pd.isna(value):
        return 1
    value = int(value)
    return 1 if value == 0 else value


def build_survival_target(n_years: int, time_to_cancer: int, followup: int):
    """Build the cumulative event target, validity mask, event time and observed flag."""
    target = np.zeros(n_years, dtype=np.int8)

    event_time = time_to_cancer - 1
    event_observed = int(event_time < n_years)

    if event_observed:
        target[event_time:] = 1
    else:
        event_time = min(followup, n_years) - 1

    y_mask = np.zeros(n_years, dtype=np.int8)
    y_mask[: event_time + 1] = 1

    return target, y_mask, event_time, event_observed


def scale_to_uint16_range(image: np.ndarray) -> np.ndarray:
    """Scale a raw image array to the [0, 1] range used by the HDF5 store."""
    return image.astype(np.float32) / 65535.0