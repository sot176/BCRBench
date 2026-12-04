
"""CSAW-CC dataset for the MIRAI model: one four-view exam per sample."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import (
    load_tabular_data,
    build_survival_target,
    build_exam_row_lookup,
    clean_time_to_cancer,
    clean_followup_years,
    map_density,
    map_cancer_type,
    pad_to_length,
)


MAX_TIME = 10
MAX_VIEWS = 2
MAX_SIDES = 2


@dataclass(frozen=True)
class CSAWImageRecord:
    """Location of one CSAW image in the HDF5 split (filename plus patient, laterality, view and date)."""
    filename: str
    patient_id: str
    exam_year: int
    laterality: str
    view: str


@dataclass(frozen=True)
class CSAWExamSample:
    """One CSAW exam (all views) for a patient and study date."""
    patient_id: str
    exam_year: int
    views: dict[str, CSAWImageRecord]


class BreastCancerRiskDatasetCSAWMirai(Dataset):
    """Exam-level CSAW dataset with four-view HDF5 input."""

    def __init__(
        self,
        csv_file: str | Path,
        image_dir: str | Path,
        mode: str,
        transforms: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        n_years: int = 5,
        h5_file: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(image_dir)
        self.mode = mode
        self.transform = transforms
        self.n_years = n_years
        self.h5_path = Path(h5_file) if h5_file else self.data_dir / f"{mode}.h5"

        if not self.h5_path.is_file():
            raise FileNotFoundError(f"HDF5 file does not exist: {self.h5_path}")

        self._h5 = None
        self._h5_pid = None

        self.data = load_tabular_data(csv_file)
        self.row_lookup = self._build_row_lookup()
        self.exam_row_lookup = build_exam_row_lookup(self.data)
        self.image_data = self._load_image_data()
        self.samples = self._build_samples()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        if index < 0 or index >= len(self.samples):
            raise IndexError(f"Index {index} out of range.")

        sample = self.samples[index]
        exam = self.image_data[sample.patient_id][sample.exam_year]

        records = [
            exam["L_CC"],
            exam["R_CC"],
            exam["L_MLO"],
            exam["R_MLO"],
        ]
        image_tensors = [self._load_image(record.filename) for record in records]

        if self.transform:
            image_tensors = [self.transform(image).squeeze(0) for image in image_tensors]

        images = torch.stack(image_tensors)
        # Use exam-level metadata: years_to_cancer is only filled on the rows
        # of the breast that developed cancer, so an exam-level lookup captures
        # a cancer in either the left or the right breast.
        curr_row = self._lookup_exam_row(sample.patient_id, sample.exam_year)

        curr_ttc = clean_time_to_cancer(curr_row["years_to_cancer"])
        curr_fu = clean_followup_years(curr_row["years_to_last_followup"])
        target, y_mask, event_time, event_observed = build_survival_target(
            self.n_years, curr_ttc, curr_fu
        )

        all_views = [0, 1, 0, 1]
        all_sides = [0, 0, 1, 1]
        all_times = [0, 0, 0, 0]
        seq_len = len(all_times)

        return {
            "images": images,
            "patient_id": sample.patient_id,
            "exam_year": sample.exam_year,
            "target": target,
            "y_mask": y_mask,
            "event_observed": event_observed,
            "event_times": event_time,
            "years_to_cancer": curr_ttc - 1,
            "years_to_last_followup": curr_fu,
            "density": map_density(curr_row["density_group"]),
            "cancer_type": map_cancer_type(curr_row["x_type"]),
            "time_seq": torch.tensor(
                pad_to_length(all_times, pad_token=MAX_TIME, max_length=seq_len),
                dtype=torch.long,
            ),
            "view_seq": torch.tensor(
                pad_to_length(all_views, pad_token=MAX_VIEWS, max_length=seq_len),
                dtype=torch.long,
            ),
            "side_seq": torch.tensor(
                pad_to_length(all_sides, pad_token=MAX_SIDES, max_length=seq_len),
                dtype=torch.long,
            ),
        }

    def _build_row_lookup(self) -> dict[str, dict]:
        """Map each image file name (and its stem) to its metadata row."""
        lookup = {}
        for row in self.data.to_dict(orient="records"):
            name = str(row["file_name"])
            lookup[name] = row
            lookup[Path(name).stem] = row
        return lookup

    def _load_image_data(self) -> dict[str, dict[int, dict[str, CSAWImageRecord]]]:
        """Index the HDF5 keys by patient, exam year, laterality and view."""
        image_data = defaultdict(lambda: defaultdict(dict))

        with h5py.File(self.h5_path, "r") as h5:
            for key in h5.keys():
                row = self.row_lookup.get(key) or self.row_lookup.get(f"{key}.png")
                if row is None:
                    row = self.row_lookup.get(Path(key).stem)
                if row is None:
                    continue

                patient_id = str(row["patient_id"])
                exam_year = int(row["exam_year"])
                laterality = "L" if row["laterality"] == "Left" else "R"
                view = str(row["viewposition"])
                exam_key = f"{laterality}_{view}"

                image_data[patient_id][exam_year][exam_key] = CSAWImageRecord(
                    filename=key,
                    patient_id=patient_id,
                    exam_year=exam_year,
                    laterality=laterality,
                    view=view,
                )

        return image_data

    def _build_samples(self) -> list[CSAWExamSample]:
        """Collect every exam that has all four required views (L/R CC and MLO)."""
        required_views = {"L_CC", "R_CC", "L_MLO", "R_MLO"}
        samples = []

        for patient_id, exams_by_year in self.image_data.items():
            for exam_year, views in exams_by_year.items():
                if required_views.issubset(views):
                    samples.append(
                        CSAWExamSample(
                            patient_id=patient_id,
                            exam_year=exam_year,
                            views=views,
                        )
                    )

        print(f"[INFO] Found {len(samples)} complete exams in '{self.mode}'")
        return samples

    def _load_image(self, key: str) -> torch.Tensor:
        """Load one grayscale image from HDF5 as a normalised [1, H, W] tensor."""
        h5 = self._get_h5()
        if key not in h5:
            raise KeyError(f"HDF5 key '{key}' not found in {self.h5_path}")

        image = np.asarray(h5[key][()])
        if image.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image for '{key}', got {image.shape}")

        image = np.ascontiguousarray(image, dtype=np.float32) / 65535.0
        return torch.from_numpy(image).unsqueeze(0)

    def _get_h5(self):
        """Return a per-process read-only HDF5 handle (reopened in each worker)."""
        pid = os.getpid()
        if self._h5 is None or self._h5_pid != pid:
            if self._h5 is not None:
                try:
                    self._h5.close()
                except Exception:
                    pass
            self._h5 = h5py.File(self.h5_path, "r")
            self._h5_pid = pid
        return self._h5

    def _lookup_row(self, record: CSAWImageRecord) -> dict:
        """Return the metadata row for a single image record."""
        row = self.row_lookup.get(record.filename)
        if row is None:
            row = self.row_lookup.get(f"{record.filename}.png")
        if row is None:
            raise KeyError(f"No CSV row matched image {record.filename}.")
        return row

    def _lookup_exam_row(self, patient_id: str, exam_year: int) -> dict:
        """Return the exam-level metadata row for a (patient_id, exam_year) pair."""
        key = (str(patient_id), int(exam_year))
        try:
            return self.exam_row_lookup[key]
        except KeyError as exc:
            raise KeyError(
                f"No CSV row matched exam ({patient_id}, {exam_year})"
            ) from exc

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_h5_pid"] = None
        return state

    def __del__(self):
        h5 = getattr(self, "_h5", None)
        if h5 is not None:
            try:
                h5.close()
            except Exception:
                pass
