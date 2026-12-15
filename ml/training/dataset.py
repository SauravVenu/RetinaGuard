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

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset


def _dataloader_worker_init(_worker_id: int) -> None:
    """Disable OpenCV internal threadpool inside forked DataLoader workers to avoid CPU thrashing."""
    cv2.setNumThreads(0)

from ml.preprocessing.aptos_audit import IMAGE_EXTENSIONS, VALID_GRADES, _DatasetReader
from ml.preprocessing.colab_data import find_existing_aptos_source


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


def validate_manifest_isolation(manifest_dir: str | Path) -> dict[str, Any]:
    """Enforce Phase 1 split-integrity and anti-leakage safeguards across manifests.

    Verifies that ``train``, ``val``, and ``test`` manifests:
    - All exist and contain valid ICDR grades ``0..4`` (rejecting unlabelled ``test.csv``).
    - Contain no duplicate ``id_code`` within any split.
    - Share zero ``id_code`` values across splits.
    - Share zero ``dup_group_id`` values across splits (when ``dup_group_id`` is present).
    - Do not contain mismatched ``split`` column labels.

    Raises:
        FileNotFoundError: If any required split manifest is missing.
        ValueError: If any split-integrity or duplicate-group leakage violation is found.
    """
    manifest_paths = resolve_manifest_paths(manifest_dir)
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    ids_by_split: dict[str, set[str]] = {}
    groups_by_split: dict[str, set[str]] = {}

    for split_name in ("train", "val", "test"):
        rows = load_manifest_rows(manifest_paths[split_name])
        seen_ids: set[str] = set()
        groups: set[str] = set()
        for row in rows:
            img_id = row["id_code"]
            if img_id in seen_ids:
                raise ValueError(
                    f"Duplicate id_code '{img_id}' inside {manifest_paths[split_name]}."
                )
            seen_ids.add(img_id)
            declared_split = row.get("split", "")
            if declared_split and declared_split != split_name:
                raise ValueError(
                    f"Split label mismatch in {manifest_paths[split_name]}: "
                    f"id_code '{img_id}' has split='{declared_split}', expected '{split_name}'."
                )
            grp = row.get("dup_group_id", "")
            if grp:
                groups.add(grp)
        rows_by_split[split_name] = rows
        ids_by_split[split_name] = seen_ids
        groups_by_split[split_name] = groups

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        id_overlap = ids_by_split[left] & ids_by_split[right]
        if id_overlap:
            raise ValueError(
                f"Image ID leakage across splits ({left} vs {right}): "
                f"{len(id_overlap)} shared id_code(s), e.g. {sorted(id_overlap)[:5]}."
            )
        group_overlap = groups_by_split[left] & groups_by_split[right]
        if group_overlap:
            raise ValueError(
                f"Duplicate-group leakage across splits ({left} vs {right}): "
                f"{len(group_overlap)} shared dup_group_id(s), e.g. {sorted(group_overlap)[:5]}."
            )

    return {
        "manifest_dir": str(manifest_dir),
        "manifest_paths": {k: str(v) for k, v in manifest_paths.items()},
        "split_counts": {k: len(v) for k, v in rows_by_split.items()},
        "unique_groups": {k: len(v) for k, v in groups_by_split.items()},
        "total_rows": sum(len(v) for v in rows_by_split.values()),
        "leakage_verified": True,
    }


def check_training_readiness(
    manifest_dir: str | Path = "manifests/splits",
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check whether verified real Phase 1 manifests and APTOS data are present locally.

    Never downloads datasets or silently generates replacement splits.
    """
    base = Path(manifest_dir)
    expected_manifests = (
        "train_ids.csv",
        "val_ids.csv",
        "test_ids.csv",
        "split_config_snapshot.yaml",
        "dataset_metadata.json",
    )
    missing_manifests = [f for f in expected_manifests if not (base / f).is_file()]
    blockers: list[str] = []

    manifest_isolation: dict[str, Any] | None = None
    if missing_manifests:
        blockers.append(
            f"Missing Phase 1 manifest files in {base}: {', '.join(missing_manifests)}"
        )
    else:
        try:
            manifest_isolation = validate_manifest_isolation(base)
        except (FileNotFoundError, ValueError) as exc:
            blockers.append(f"Phase 1 manifest validation failed: {exc}")

    found_source = find_existing_aptos_source(explicit_path=source_path)
    if found_source is None:
        blockers.append("Real APTOS 2019 dataset archive or extracted directory not found locally.")

    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        blockers.append("No CUDA GPU detected in current environment (Colab GPU recommended for real training).")

    return {
        "ready_for_real_training": len(blockers) == 0,
        "manifest_dir": str(base),
        "missing_manifests": missing_manifests,
        "manifest_isolation": manifest_isolation,
        "dataset_source_found": str(found_source) if found_source is not None else None,
        "cuda_available": cuda_available,
        "blockers": blockers,
    }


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
    include_test: bool = True,
    verify_isolation: bool = True,
) -> dict[str, DataLoader]:
    """Build reproducible train, val, (and optionally test) DataLoaders from Phase 1 manifests."""
    if verify_isolation:
        validate_manifest_isolation(manifest_dir)

    manifest_paths = resolve_manifest_paths(manifest_dir)
    generator = torch.Generator()
    generator.manual_seed(seed)

    datasets: dict[str, FundusManifestDataset] = {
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
    }
    if include_test:
        datasets["test"] = FundusManifestDataset(
            load_manifest_rows(manifest_paths["test"]),
            source_path=source_path,
            transform=eval_transform,
        )

    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs = {
            "worker_init_fn": _dataloader_worker_init,
            "persistent_workers": True,
            "prefetch_factor": 2,
        }

    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
            drop_last=False,
            **worker_kwargs,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            **worker_kwargs,
        ),
    }
    if include_test:
        loaders["test"] = DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            **worker_kwargs,
        )
    return loaders
