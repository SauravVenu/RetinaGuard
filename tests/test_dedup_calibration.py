"""Synthetic unit tests for two-stage verified deduplication and bounded clustering.

Covers:
1. Exact SHA-256 preservation.
2. Border cropping before hashing (invariance to camera black margins + resistance
   to false collisions between unrelated eyes on identical circular FOVs).
3. Stage-1 dual pHash + dHash candidate matching + Stage-2 masked NCC & SSIM.
4. Empirical threshold evaluation utility (`evaluate_similarity_thresholds`).
5. Complete-linkage bounded-diameter clustering blocking transitive mega-chains.
6. Group-size histogram, cluster-diameter, and label-conflict diagnostics.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from ml.preprocessing.dedup import (
    DedupConfig,
    ImageDedupFeature,
    cluster_verified_duplicates,
    compute_visual_similarity,
    evaluate_similarity_thresholds,
    extract_dedup_feature,
    hamming_distance_int,
)


def _make_detailed_fundus(
    seed: int,
    width: int = 440,
    height: int = 340,
    radius: int = 140,
    center_offset: tuple[int, int] = (0, 0),
    brightness: int = 135,
) -> np.ndarray:
    """Render a synthetic fundus image with distinct optic disc, vessels, and lesions."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cx = width // 2 + center_offset[0]
    cy = height // 2 + center_offset[1]

    cv2.circle(
        img,
        (cx, cy),
        radius,
        (min(255, brightness + 20), int(brightness * 0.68), int(brightness * 0.36)),
        thickness=-1,
    )
    side = -1 if rng.random() < 0.5 else 1
    ox = cx + side * int(rng.integers(radius // 4, radius // 2))
    oy = cy + int(rng.integers(-radius // 4, radius // 4))
    cv2.circle(
        img,
        (ox, oy),
        max(8, int(radius * 0.16)),
        (min(255, brightness + 80), min(255, brightness + 65), min(255, brightness + 20)),
        thickness=-1,
    )
    for _ in range(10):
        ang = rng.uniform(0, 2 * np.pi)
        ln = rng.uniform(0.35, 0.85) * radius
        x2 = int(np.clip(ox + np.cos(ang) * ln, cx - radius + 6, cx + radius - 6))
        y2 = int(np.clip(oy + np.sin(ang) * ln, cy - radius + 6, cy + radius - 6))
        cv2.line(img, (ox, oy), (x2, y2), (max(0, brightness - 75), 18, 12), int(rng.integers(1, 4)))
    for _ in range(8):
        lx = cx + int(rng.integers(-radius // 2, radius // 2))
        ly = cy + int(rng.integers(-radius // 2, radius // 2))
        col = (240, 225, 130) if rng.random() < 0.5 else (90, 15, 10)
        cv2.circle(img, (lx, ly), int(rng.integers(3, 9)), col, thickness=-1)
    return img


def _jpeg_reencode(rgb: np.ndarray, quality: int = 60) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.uint8)


def test_border_cropping_matches_padded_copy_and_separates_unrelated_same_fov_eyes() -> None:
    cfg = DedupConfig()
    eye_a = _make_detailed_fundus(seed=101, width=440, height=340, radius=140)
    # Same eye inside a much wider black-bordered canvas + JPEG re-encode
    eye_a_padded_jpeg = _jpeg_reencode(
        _make_detailed_fundus(seed=101, width=640, height=420, radius=140, center_offset=(55, -20)),
        quality=55,
    )
    # Completely different eye on the EXACT SAME circular FOV and borders as eye_a
    eye_b_same_fov = _make_detailed_fundus(seed=202, width=440, height=340, radius=140)

    fa = extract_dedup_feature("eye_a", 1, "sha_a", eye_a, cfg)
    fa_dup = extract_dedup_feature("eye_a_dup", 1, "sha_a_dup", eye_a_padded_jpeg, cfg)
    fb = extract_dedup_feature("eye_b", 3, "sha_b", eye_b_same_fov, cfg)

    ncc_dup, ssim_dup = compute_visual_similarity(
        fa.thumb_clahe, fa.thumb_mask, fa_dup.thumb_clahe, fa_dup.thumb_mask
    )
    ncc_neg, ssim_neg = compute_visual_similarity(
        fa.thumb_clahe, fa.thumb_mask, fb.thumb_clahe, fb.thumb_mask
    )

    assert ncc_dup >= cfg.min_ncc and ssim_dup >= cfg.min_ssim
    assert ncc_neg < 0.70

    id_to_group, diag = cluster_verified_duplicates([fa, fa_dup, fb], config=cfg)
    assert id_to_group["eye_a"] == id_to_group["eye_a_dup"]
    assert id_to_group["eye_b"] != id_to_group["eye_a"]
    assert diag["multi_image_duplicate_groups"] == 1
    assert diag["max_group_size"] == 2
    assert diag["label_conflict_group_count"] == 0


def test_exact_sha256_preserved_and_diagnostics_report_conflicts_and_diameters() -> None:
    cfg = DedupConfig()
    eye = _make_detailed_fundus(seed=505)
    eye_near = _jpeg_reencode(np.clip(eye.astype(np.float32) * 1.12, 0, 255).astype(np.uint8), quality=65)
    other = _make_detailed_fundus(seed=606)

    f1 = extract_dedup_feature("img_1", 0, "same_sha", eye, cfg)
    f2 = extract_dedup_feature("img_2", 2, "same_sha", eye, cfg)       # exact dup + conflicting label
    f3 = extract_dedup_feature("img_3", 0, "near_sha", eye_near, cfg)  # verified near dup
    f4 = extract_dedup_feature("img_4", 4, "other_sha", other, cfg)

    id_to_group, diag = cluster_verified_duplicates([f1, f2, f3, f4], config=cfg)
    assert id_to_group["img_1"] == id_to_group["img_2"] == id_to_group["img_3"]
    assert id_to_group["img_4"] != id_to_group["img_1"]

    assert diag["exact_duplicate_groups"] == 1
    assert diag["exact_duplicate_images"] == 2
    assert diag["multi_image_duplicate_groups"] == 1
    assert diag["max_group_size"] == 3
    assert diag["group_size_histogram"] == {"1": 1, "3": 1}
    assert diag["label_conflict_group_count"] == 1
    assert diag["largest_groups"][0]["max_phash_diameter"] <= cfg.max_cluster_phash_diameter
    assert diag["largest_groups"][0]["min_ncc"] >= cfg.min_cluster_ncc
    assert len(diag["threshold_sensitivity"]) >= 3


def test_bounded_complete_linkage_prevents_transitive_chaining_mega_clusters() -> None:
    """Construct a chain A -- B -- C where (A,B) and (B,C) pass Stage-2 but (A,C) fails.

    Unbounded single-linkage Union-Find would merge {A, B, C} into one mega-cluster.
    Complete-linkage bounded-diameter clustering must block the bridge merge and log it.
    """
    mask = np.ones((64, 64), dtype=bool)
    rng = np.random.default_rng(77)
    base_a = rng.integers(30, 220, size=(64, 64), dtype=np.uint8)
    base_c = rng.integers(30, 220, size=(64, 64), dtype=np.uint8)
    # Bridge B is a 55/45 linear blend of A and C so corr(A,B) and corr(B,C) are high,
    # while A and C are independent random patterns with corr(A,C) ~ 0.
    bridge_b = np.clip(0.52 * base_a.astype(np.float64) + 0.48 * base_c.astype(np.float64), 0, 255).astype(np.uint8)

    ncc_ab, ssim_ab = compute_visual_similarity(base_a, mask, bridge_b, mask)
    ncc_bc, ssim_bc = compute_visual_similarity(bridge_b, mask, base_c, mask)
    ncc_ac, _ = compute_visual_similarity(base_a, mask, base_c, mask)
    assert ncc_ab > 0.65 and ncc_bc > 0.65 and abs(ncc_ac) < 0.25

    # Set hashes so (A,B) dist=2, (B,C) dist=2, (A,C) dist=4 (or low NCC blocks merge).
    feat_a = ImageDedupFeature("img_a", 0, "sha_a", phash=0b0000, dhash=0b0000, thumb_clahe=base_a, thumb_mask=mask)
    feat_b = ImageDedupFeature("img_b", 1, "sha_b", phash=0b0011, dhash=0b0011, thumb_clahe=bridge_b, thumb_mask=mask)
    feat_c = ImageDedupFeature("img_c", 4, "sha_c", phash=0b1111, dhash=0b1111, thumb_clahe=base_c, thumb_mask=mask)

    cfg = DedupConfig(
        max_phash_distance=4,
        max_dhash_distance=4,
        min_ncc=min(ncc_ab, ncc_bc) - 0.05,
        min_ssim=min(ssim_ab, ssim_bc) - 0.05,
        max_cluster_phash_diameter=6,
        max_cluster_dhash_diameter=6,
        min_cluster_ncc=0.60,
        min_cluster_ssim=0.40,
        max_cluster_size=20,
    )
    id_to_group, diag = cluster_verified_duplicates([feat_a, feat_b, feat_c], config=cfg)

    # A and C MUST NOT end up in the same cluster despite both matching B.
    assert id_to_group["img_a"] != id_to_group["img_c"]
    assert diag["max_group_size"] == 2
    assert diag["blocked_chaining_edge_count"] >= 1
    assert diag["blocked_chaining_examples"][0]["reason"] == "visual_similarity_below_cluster_floor"


def test_evaluate_similarity_thresholds_computes_precision_recall_f1() -> None:
    labelled_pairs = [
        {"is_duplicate": True, "phash_dist": 2, "dhash_dist": 2, "ncc": 0.96, "ssim": 0.92},
        {"is_duplicate": True, "phash_dist": 6, "dhash_dist": 5, "ncc": 0.91, "ssim": 0.84},
        {"is_duplicate": False, "phash_dist": 6, "dhash_dist": 5, "ncc": 0.45, "ssim": 0.58},
        {"is_duplicate": False, "phash_dist": 18, "dhash_dist": 16, "ncc": 0.12, "ssim": 0.30},
    ]
    rows = evaluate_similarity_thresholds(
        labelled_pairs,
        ncc_grid=(0.85, 0.90, 0.95),
        ssim_grid=(0.75, 0.80),
        max_phash_distance=10,
        max_dhash_distance=10,
    )
    at_90_80 = next(r for r in rows if r["min_ncc"] == 0.90 and r["min_ssim"] == 0.80)
    assert at_90_80["precision"] == 1.0
    assert at_90_80["recall"] == 1.0
    assert at_90_80["f1"] == 1.0
    assert at_90_80["fpr"] == 0.0
