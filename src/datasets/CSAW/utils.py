# datasets/utils.py

"""Shared helpers for the CSAW datasets (image loading, metadata lookup and survival targets)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pathlib import Path
from typing import Union

def pad_to_length(values, pad_token: int, max_length: int) -> np.ndarray:
    values = list(values)[-max_length:]
    return np.array([pad_token] * (max_length - len(values)) + values)

def normalize_uint16(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    return img / 65535.0


def load_image_tensor(path: Union[str, Path]) -> torch.Tensor:
    with Image.open(path) as img:
        img = np.array(img).astype(np.float32)

    img = normalize_uint16(img)

    tensor = torch.from_numpy(img).float()
    return tensor.unsqueeze(0)


def clean_time_to_cancer(value) -> int:
    if pd.isna(value):
        return 6
    value = int(value)
    return 1 if value == 0 else value


def clean_followup_years(value) -> int:
    if pd.isna(value):
        return 1
    value = int(value)
    return 1 if value == 0 else value


def build_survival_target(n_years: int, time_to_cancer: int, followup: int):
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


def map_density(x):
    """Map a density group label ("A"-"C") to an integer id (-1 if unknown)."""
    return torch.tensor({"A": 1, "B": 2, "C": 3}.get(x, -1))



def map_cancer_type(x):
    return torch.tensor({1: 1, 2: 2, 3: 3}.get(x, -1))


def load_tabular_data(csv_file):
    return pd.read_csv(csv_file, low_memory=False)


def build_row_lookup(df):
    lookup = {}

    for _, row in df.iterrows():

        key = (
            str(row["patient_id"]),
            row.get("laterality"),
            row.get("viewposition"),
            row.get("exam_year"),
        )

        lookup[key] = row

    return lookup


def _exam_row_priority(row) -> tuple:
    """Rank CSV rows for selecting one representative row per exam.

    In CSAW ``years_to_cancer`` is only filled on the rows belonging to the
    breast that developed cancer.  A row carrying a time-to-cancer value
    therefore wins over a row with a missing value, and the earliest cancer
    wins when both breasts have one.  For cancer-free exams all values are
    missing, so prefer the historical R_CC lookup order.
    """
    raw_ttc = row.get("years_to_cancer")
    try:
        ttc = None if pd.isna(raw_ttc) else float(raw_ttc)
        if ttc is not None and np.isnan(ttc):
            ttc = None
    except (TypeError, ValueError):
        ttc = None

    ttc_priority = (1, 0.0) if ttc is None else (0, ttc)

    laterality = "L" if str(row.get("laterality", "")).strip() == "Left" else "R"
    view = str(row.get("viewposition", "")).strip()
    view_priority = {
        ("R", "CC"): 0,
        ("R", "MLO"): 1,
        ("L", "CC"): 2,
        ("L", "MLO"): 3,
    }.get((laterality, view), 4)

    return (*ttc_priority, view_priority)


def build_exam_row_lookup(df):
    """Map ``(patient_id, exam_year)`` to one row for the whole exam.

    Aggregates all rows for the exam and picks the one carrying the earliest
    time-to-cancer (falling back to R_CC for cancer-free exams), so a cancer
    in either breast is reflected in the exam-level label.
    """
    lookup = {}

    for _, row in df.iterrows():
        key = (str(row["patient_id"]), int(row["exam_year"]))
        previous = lookup.get(key)
        if previous is None or _exam_row_priority(row) < _exam_row_priority(previous):
            lookup[key] = row

    return lookup