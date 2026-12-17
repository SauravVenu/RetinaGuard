"""Deterministic 224x224 fundus preprocessing cache for fast Colab GPU training.

Scientific equivalence guarantee:
``preprocess_fundus_image()`` (border cropping -> centered square pad -> 224x224
resize -> LAB CLAHE + Ben Graham Gaussian contrast normalization) is strictly
per-image and deterministic. It computes zero cross-image or dataset-level
statistics, so caching its 224x224 RGB PNG output once per image produces
bit-for-bit identical pixel arrays to on-the-fly preprocessing with zero
cross-split leakage.

Random training augmentations (flips, rotation, brightness/contrast jitter)
still execute fresh every epoch on top of the cached 224x224 images.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ml.preprocessing.aptos_audit import _DatasetReader
from ml.preprocessing.fundus import PreprocessingConfig, preprocess_fundus_image
from ml.training.dataset import load_manifest_rows, resolve_manifest_paths


def compute_preprocessing_fingerprint(config: PreprocessingConfig) -> str:
    """Return a deterministic SHA-256 fingerprint of ``PreprocessingConfig``."""
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_preprocessed_cache(
    *,
    source_path: str | Path,
    manifest_dir: str | Path,
    cache_dir: str | Path,
    preprocessing_config: PreprocessingConfig,
    splits: tuple[str, ...] = ("train", "val"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Pre-compute deterministic 224x224 RGB PNGs once per manifest image.

    Skips images already cached under the matching ``PreprocessingConfig``
    fingerprint so resuming after Colab disconnects is instant.
    """
    cv2.setNumThreads(0)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_sha = compute_preprocessing_fingerprint(preprocessing_config)
    meta_path = out_dir / "cache_manifest.json"
    if meta_path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing_meta.get("preprocessing_config_sha256") != cfg_sha:
            raise ValueError(
                f"Existing preprocessing cache at {out_dir} was built with a different "
                "PreprocessingConfig. Use a clean cache directory to avoid preprocessing drift."
            )

    manifest_paths = resolve_manifest_paths(manifest_dir)
    target_ids: list[str] = []
    seen: set[str] = set()
    for split_name in splits:
        for row in load_manifest_rows(manifest_paths[split_name]):
            img_id = row["id_code"]
            if img_id not in seen:
                seen.add(img_id)
                target_ids.append(img_id)

    missing_ids = [img_id for img_id in target_ids if not (out_dir / f"{img_id}.png").is_file()]
    t0 = time.time()
    written = 0

    if missing_ids:
        if verbose:
            print(
                f"[cache] Pre-caching {len(missing_ids)}/{len(target_ids)} deterministic "
                f"{preprocessing_config.target_size}x{preprocessing_config.target_size} PNGs -> {out_dir} ...",
                flush=True,
            )
        with _DatasetReader(source_path) as reader:
            img_index = reader.index_train_images()
            for idx, img_id in enumerate(missing_ids, start=1):
                entry = img_index.get(img_id)
                if entry is None:
                    raise FileNotFoundError(
                        f"Manifest id_code '{img_id}' not found in dataset source {source_path}."
                    )
                raw_bytes = reader.read_bytes(entry)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
                processed = preprocess_fundus_image(rgb, config=preprocessing_config)
                dest = out_dir / f"{img_id}.png"
                # compress_level=1 is lossless PNG with minimal CPU encode/decode overhead.
                Image.fromarray(processed, mode="RGB").save(dest, format="PNG", compress_level=1)
                written += 1
                if verbose and (idx % 500 == 0 or idx == len(missing_ids)):
                    elapsed = time.time() - t0
                    print(
                        f"[cache] {idx}/{len(missing_ids)} cached ({elapsed:.1f}s)",
                        flush=True,
                    )
    elif verbose:
        print(
            f"[cache] Reusing {len(target_ids)} already-cached deterministic "
            f"{preprocessing_config.target_size}x{preprocessing_config.target_size} PNGs in {out_dir}.",
            flush=True,
        )

    duration_sec = round(time.time() - t0, 2)
    meta = {
        "cache_dir": str(out_dir),
        "preprocessing_config": asdict(preprocessing_config),
        "preprocessing_config_sha256": cfg_sha,
        "splits_cached": list(splits),
        "total_images": len(target_ids),
        "newly_written": written,
        "reused_existing": len(target_ids) - written,
        "duration_sec": duration_sec,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
