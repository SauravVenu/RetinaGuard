"""Phase 2: Reusable PyTorch Dataset and DataLoader utilities for Phase 1 manifests.

Supports loading images seamlessly from either:
- An existing APTOS ``.zip`` archive (lazy per-worker ``ZipFile`` handle so
  ``DataLoader(..., num_workers>0)`` works safely in Google Colab), OR
- An extracted directory containing ``train_images/`` or image files.
"""

from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from ml.preprocessing.aptos_audit import IMAGE_EXTENSIONS, VALID_GRADES, _DatasetReader


def load_manifest_rows(manifest_csv: str | Path) -> list[dict[str, Any]]:
    """Read a Phase 1 split manifest CSV (``train_ids.csv`` or ``train.csv``)."""
    path = Path(manifest_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest CSV not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        if "id_code" not in cols or "diagnosis" not in cols:
            raise ValueError(
                f"Manifest {path} must contain 'id_code' and 'diagnosis' columns; found {sorted(cols)}"
            )
        for row in reader:
            img_id = str(row["id_code"]).strip()
            grade = int(row["diagnosis"])
            if grade not in VALID_GRADES:
                raise ValueError(f"Invalid DR grade {grade} for id_code '{img_id}' in {path}")
            rows.append(
                {
                    "id_code": img_id,
                    "diagnosis": grade,
                    "split": str(row.get("split", "")).strip(),
                    "dup_group_id": str(row.get("dup_group_id", "")).strip(),
                    "image_entry": str(row.get("image_entry", "")).strip(),
                }
            )
    if not rows:
        raise ValueError(f"Split manifest {path} contains zero rows.")
    return rows


class FundusManifestDataset(Dataset):
    """PyTorch Dataset backed by a Phase 1 manifest CSV and a ZIP or directory source."""

    def __init__(
        self,
        manifest_rows: list[dict[str, Any]],
        source_path: str | Path,
        transform: Callable[[np.ndarray], torch.Tensor],
        *,
        image_index: dict[str, str] | None = None,
    ) -> None:
        self.rows = list(manifest_rows)
        self.source_path = Path(source_path)
        if not self.source_path.exists():
            raise FileNotFoundError(f"Dataset source not found: {self.source_path}")
        self.is_zip = self.source_path.is_file() and self.source_path.suffix.lower() == ".zip"
        self.transform = transform

        # Build id_code -> entry mapping once up front so __getitem__ is O(1).
        if image_index is not None:
            self._id_to_entry = dict(image_index)
        else:
            with _DatasetReader(self.source_path) as reader:
                self._id_to_entry = reader.index_train_images()
                self._raw_entry_map = dict(reader._entries)
        if image_index is not None:
            self._raw_entry_map = {}

        # Verify all manifest rows resolve to a real entry before training begins.
        self._resolved_refs: list[str] = []
        missing_ids: list[str] = []
        for row in self.rows:
            img_id = row["id_code"]
            entry = row.get("image_entry") or self._id_to_entry.get(img_id)
            if not entry:
                missing_ids.append(img_id)
                continue
            if self.is_zip:
                self._resolved_refs.append(self._raw_entry_map.get(entry, entry))
            else:
                candidate = Path(entry)
                if candidate.is_file():
                    self._resolved_refs.append(str(candidate))
                else:
                    mapped = self._raw_entry_map.get(entry) or str(self.source_path / entry)
                    self._resolved_refs.append(mapped)

        if missing_ids:
            raise FileNotFoundError(
                f"{len(missing_ids)} manifest id_code(s) not found in {self.source_path}, "
                f"e.g. {missing_ids[:5]}"
            )

        # Lazy per-process ZipFile handle (pickle-safe for DataLoader multiprocessing).
        self._zf: zipfile.ZipFile | None = None
        self._zf_pid: int | None = None

    def _get_zipfile(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._zf is None or self._zf_pid != pid:
            if self._zf is not None:
                self._zf.close()
            self._zf = zipfile.ZipFile(self.source_path, "r")
            self._zf_pid = pid
        return self._zf

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_zf"] = None
        state["_zf_pid"] = None
        return state

    def __len__(self) -> int:
        return len(self.rows)

    def _load_rgb(self, idx: int) -> np.ndarray:
        ref = self._resolved_refs[idx]
        img_id = self.rows[idx]["id_code"]
        try:
            if self.is_zip:
                raw_bytes = self._get_zipfile().read(ref)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    return np.asarray(img.convert("RGB"), dtype=np.uint8)
            with Image.open(ref) as img:
                img.load()
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, KeyError, ValueError) as exc:
            raise ValueError(f"Failed to decode fundus image '{img_id}' ({ref}): {exc}") from exc

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        rgb = self._load_rgb(idx)
        tensor = self.transform(rgb)
        return {
            "image": tensor,
            "label": torch.tensor(int(row["diagnosis"]), dtype=torch.long),
            "id_code": row["id_code"],
        }


def resolve_manifest_paths(manifest_dir: str | Path) -> dict[str, Path]:
    """Locate train/val/test CSVs in either ``manifests/splits/`` or ``artifacts/splits/``."""
    base = Path(manifest_dir)
    result: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        id_only = base / f"{split}_ids.csv"
        runtime = base / f"{split}.csv"
        if id_only.is_file():
            result[split] = id_only
        elif runtime.is_file():
            result[split] = runtime
        else:
            raise FileNotFoundError(
                f"Could not find {split}_ids.csv or {split}.csv in {base}"
            )
    return result


def create_dataloaders(
    *,
    manifest_dir: str | Path,
    source_path: str | Path,
    train_transform: Callable,
    eval_transform: Callable,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = False,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Build reproducible train, val, and test DataLoaders from Phase 1 manifests."""
    manifest_paths = resolve_manifest_paths(manifest_dir)
    generator = torch.Generator()
    generator.manual_seed(seed)

    datasets = {
        "train": FundusManifestDataset(
            load_manifest_rows(manifest_paths["train"]),
            source_path=source_path,
            transform=train_transform,
        ),
        "val": FundusManifestDataset(
            load_manifest_rows(manifest_paths["val"]),
            source_path=source_path,
            transform=eval_transform,
        ),
        "test": FundusManifestDataset(
            load_manifest_rows(manifest_paths["test"]),
            source_path=source_path,
            transform=eval_transform,
        ),
    }

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }
