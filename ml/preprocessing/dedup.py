"""Two-stage verified near-duplicate detection and bounded-diameter clustering.

Designed specifically for retinal fundus photographs (APTOS 2019), solving two
classic failure modes of naive perceptual hashing on circular fundus frames:
1. Raw uncropped black borders dominate low-resolution 9x8 dHash gradients,
   causing unrelated eyes from the same camera to collide.
2. Unbounded single-linkage Union-Find chains weakly similar pairs across
   intermediate hops into false-positive mega-clusters with conflicting labels.

Pipeline:
- Preserve exact byte duplicates via SHA-256 (always grouped together).
- Crop black fundus borders via ``crop_black_borders`` before hashing.
- Stage 1 (candidate recall): 64-bit 2D DCT ``pHash`` AND 64-bit ``dHash``
  computed on CLAHE-normalized cropped fundus interiors.
- Stage 2 (precision verification): masked Pearson NCC and masked SSIM on
  64x64 cropped grayscale fundus interiors.
- Clustering: bounded-diameter complete-linkage agglomerative merging sorted
  by descending visual similarity, preventing transitive chaining mega-clusters
  and logging every blocked chaining edge and cluster-diameter diagnostic.

Note on left/right eyes: Stage-2 verification checks direct spatial alignment
(no horizontal flip) so genuinely duplicated/re-encoded images are captured
without spuriously merging mirror-symmetric left and right eyes of unrelated
or distinct grades.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from ml.preprocessing.fundus import crop_black_borders, validate_rgb_image

# 8-bit popcount lookup table for fast vectorized 64-bit Hamming distance checks.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class DedupConfig:
    """Configuration for two-stage verified duplicate detection and clustering."""

    border_threshold: int = 10
    min_crop_fraction: float = 0.25
    thumb_size: int = 64
    hash_size: int = 8
    phash_highfreq_factor: int = 4
    # Stage-1 candidate recall thresholds (on border-cropped fundus interiors)
    max_phash_distance: int = 12
    max_dhash_distance: int = 12
    # Stage-2 visual verification thresholds (empirically evaluated, see docs/DEDUP_THRESHOLD_CALIBRATION.md)
    min_ncc: float = 0.88
    min_ssim: float = 0.80
    # Complete-linkage cluster-diameter & size guards preventing transitive mega-chains
    max_cluster_phash_diameter: int = 14
    max_cluster_dhash_diameter: int = 14
    min_cluster_ncc: float = 0.85
    min_cluster_ssim: float = 0.75
    max_cluster_size: int = 20


@dataclass(frozen=True)
class ImageDedupFeature:
    """Compact per-image fingerprint extracted from a border-cropped fundus image."""

    id_code: str
    diagnosis: int
    sha256: str
    phash: int
    dhash: int
    thumb_clahe: np.ndarray  # (thumb_size, thumb_size) uint8
    thumb_mask: np.ndarray   # (thumb_size, thumb_size) bool


def hamming_distance_int(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (int(a) ^ int(b)).bit_count()


def compute_phash_int(
    cropped_gray: np.ndarray,
    hash_size: int = 8,
    highfreq_factor: int = 4,
) -> int:
    """Compute a 64-bit 2D DCT perceptual hash (pHash) on a cropped grayscale fundus."""
    dct_size = hash_size * highfreq_factor
    resized = cv2.resize(cropped_gray, (dct_size, dct_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(resized.astype(np.float32))
    low_freq = dct[:hash_size, :hash_size]
    # Exclude DC term (0, 0) from median so global exposure shifts do not flip hash bits.
    ac_coeffs = low_freq.flatten()[1:]
    median_val = float(np.median(ac_coeffs))
    bits = (low_freq > median_val).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_cropped_dhash_int(
    cropped_gray: np.ndarray,
    hash_size: int = 8,
) -> int:
    """Compute a 64-bit horizontal difference hash (dHash) on a cropped grayscale fundus."""
    resized = cv2.resize(
        cropped_gray,
        (hash_size + 1, hash_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.int16)
    bits = (resized[:, 1:] > resized[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def prepare_dedup_thumbnail(
    image_rgb: np.ndarray,
    border_threshold: int = 10,
    min_crop_fraction: float = 0.25,
    thumb_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop black fundus borders and return a CLAHE-normalized thumbnail + interior mask.

    Returns:
        ``(thumb_clahe, thumb_mask)`` where ``thumb_clahe`` is ``(thumb_size, thumb_size)``
        ``uint8`` grayscale and ``thumb_mask`` is a slightly eroded boolean mask of the
        retinal interior so outer border ring artifacts do not distort similarity metrics.
    """
    rgb = validate_rgb_image(image_rgb)
    cropped = crop_black_borders(
        rgb,
        border_threshold=border_threshold,
        min_crop_fraction=min_crop_fraction,
    )
    gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
    gray_thumb = cv2.resize(gray, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)

    raw_mask = (gray_thumb > border_threshold).astype(np.uint8) * 255
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(raw_mask, erode_kernel, iterations=1) > 0
    thumb_mask = eroded if int(np.count_nonzero(eroded)) >= 64 else (raw_mask > 0)
    if int(np.count_nonzero(thumb_mask)) < 64:
        thumb_mask = np.ones((thumb_size, thumb_size), dtype=bool)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    thumb_clahe = clahe.apply(gray_thumb)
    return thumb_clahe, thumb_mask


def extract_dedup_feature(
    id_code: str,
    diagnosis: int,
    sha256: str,
    image_rgb: np.ndarray,
    config: DedupConfig | None = None,
) -> ImageDedupFeature:
    """Extract border-cropped pHash, dHash, and 64x64 CLAHE interior thumbnail."""
    cfg = config or DedupConfig()
    thumb_clahe, thumb_mask = prepare_dedup_thumbnail(
        image_rgb,
        border_threshold=cfg.border_threshold,
        min_crop_fraction=cfg.min_crop_fraction,
        thumb_size=cfg.thumb_size,
    )
    # Zero outside the detected fundus mask so residual black corners cannot dominate hashes.
    masked_for_hash = thumb_clahe.copy()
    if np.any(thumb_mask) and not np.all(thumb_mask):
        masked_for_hash[~thumb_mask] = 0

    phash = compute_phash_int(
        masked_for_hash,
        hash_size=cfg.hash_size,
        highfreq_factor=cfg.phash_highfreq_factor,
    )
    dhash = compute_cropped_dhash_int(masked_for_hash, hash_size=cfg.hash_size)
    return ImageDedupFeature(
        id_code=id_code,
        diagnosis=int(diagnosis),
        sha256=sha256,
        phash=phash,
        dhash=dhash,
        thumb_clahe=thumb_clahe,
        thumb_mask=thumb_mask,
    )


def compute_visual_similarity(
    thumb_a: np.ndarray,
    mask_a: np.ndarray,
    thumb_b: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[float, float]:
    """Compute masked Pearson NCC and masked SSIM between two cropped thumbnails.

    Both metrics are computed strictly over the joint retinal interior mask
    (falling back to the full frame only if the joint mask is tiny).
    """
    a = thumb_a.astype(np.float64)
    b = thumb_b.astype(np.float64)
    joint = mask_a & mask_b
    if int(np.count_nonzero(joint)) < 64:
        joint = np.ones_like(mask_a, dtype=bool)

    # 1. Masked Pearson Normalized Cross-Correlation (NCC)
    va = a[joint]
    vb = b[joint]
    va_c = va - float(np.mean(va))
    vb_c = vb - float(np.mean(vb))
    denom = float(np.linalg.norm(va_c) * np.linalg.norm(vb_c))
    if denom < 1e-12:
        ncc = 1.0 if float(np.mean(np.abs(va - vb))) < 1e-6 else 0.0
    else:
        ncc = float(np.clip(np.dot(va_c, vb_c) / denom, -1.0, 1.0))

    # 2. Masked Structural Similarity (Wang et al. 2004 SSIM with 7x7 Gaussian window)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = np.maximum(cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a2, 0.0)
    sigma_b2 = np.maximum(cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b2, 0.0)
    sigma_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    ssim = float(np.clip(np.mean(ssim_map[joint]), -1.0, 1.0))
    return ncc, ssim


def evaluate_similarity_thresholds(
    labelled_pairs: Sequence[dict[str, Any]],
    ncc_grid: Sequence[float] = (0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95),
    ssim_grid: Sequence[float] = (0.65, 0.70, 0.75, 0.80, 0.85),
    max_phash_distance: int = 8,
    max_dhash_distance: int = 8,
) -> list[dict[str, Any]]:
    """Evaluate precision, recall, F1, and FPR across (min_ncc, min_ssim) thresholds.

    Each item in ``labelled_pairs`` must contain:
        ``is_duplicate`` (bool), ``phash_dist`` (int), ``dhash_dist`` (int),
        ``ncc`` (float), ``ssim`` (float).
    """
    results: list[dict[str, Any]] = []
    for min_ncc in ncc_grid:
        for min_ssim in ssim_grid:
            tp = fp = tn = fn = 0
            for pair in labelled_pairs:
                pred = (
                    pair["phash_dist"] <= max_phash_distance
                    and pair["dhash_dist"] <= max_dhash_distance
                    and pair["ncc"] >= min_ncc
                    and pair["ssim"] >= min_ssim
                )
                truth = bool(pair["is_duplicate"])
                if pred and truth:
                    tp += 1
                elif pred and not truth:
                    fp += 1
                elif not pred and not truth:
                    tn += 1
                else:
                    fn += 1

            precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            results.append(
                {
                    "min_ncc": float(min_ncc),
                    "min_ssim": float(min_ssim),
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "fpr": round(fpr, 4),
                }
            )
    return results


def _run_bounded_clustering(
    features: list[ImageDedupFeature],
    verified_edges: list[tuple[int, int, int, int, float, float]],
    sim_cache: dict[tuple[int, int], tuple[float, float]],
    cfg: DedupConfig,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    """Complete-linkage bounded-diameter clustering on top of exact SHA-256 cores."""
    n = len(features)

    # Step 1: Collapse exact SHA-256 duplicates into immutable core clusters.
    sha_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, feat in enumerate(features):
        sha_to_indices[feat.sha256].append(idx)

    clusters: dict[int, list[int]] = {}
    node_to_cluster: list[int] = [0] * n
    for members in sha_to_indices.values():
        cid = min(members)
        clusters[cid] = sorted(members)
        for m in members:
            node_to_cluster[m] = cid

    def _pair_sim(i: int, j: int) -> tuple[float, float]:
        key = (i, j) if i < j else (j, i)
        if key not in sim_cache:
            sim_cache[key] = compute_visual_similarity(
                features[key[0]].thumb_clahe,
                features[key[0]].thumb_mask,
                features[key[1]].thumb_clahe,
                features[key[1]].thumb_mask,
            )
        return sim_cache[key]

    # Step 2: Sort verified Stage-2 edges descending by visual similarity (deterministic tie-break).
    sorted_edges = sorted(
        verified_edges,
        key=lambda e: (
            -(0.5 * e[4] + 0.5 * e[5]),
            e[2],
            e[3],
            features[e[0]].id_code,
            features[e[1]].id_code,
        ),
    )

    blocked_chaining: list[dict[str, Any]] = []

    for u, v, p_dist, d_dist, ncc, ssim in sorted_edges:
        ca = node_to_cluster[u]
        cb = node_to_cluster[v]
        if ca == cb:
            continue

        members_a = clusters[ca]
        members_b = clusters[cb]

        # Guard 1: Hard cluster size ceiling against runaway mega-clusters.
        if len(members_a) + len(members_b) > cfg.max_cluster_size:
            blocked_chaining.append(
                {
                    "id_a": features[u].id_code,
                    "id_b": features[v].id_code,
                    "reason": "max_cluster_size",
                    "combined_size": len(members_a) + len(members_b),
                    "edge_ncc": round(ncc, 4),
                    "edge_ssim": round(ssim, 4),
                }
            )
            continue

        # Guard 2: Complete-linkage cross-pair check (bounded hash diameter + visual floor).
        merge_ok = True
        reject_reason = ""
        worst_p = p_dist
        worst_d = d_dist
        worst_ncc = ncc
        worst_ssim = ssim

        for x in members_a:
            fx = features[x]
            for y in members_b:
                fy = features[y]
                if fx.sha256 == fy.sha256:
                    continue
                px = hamming_distance_int(fx.phash, fy.phash)
                dx = hamming_distance_int(fx.dhash, fy.dhash)
                if px > worst_p:
                    worst_p = px
                if dx > worst_d:
                    worst_d = dx
                if px > cfg.max_cluster_phash_diameter or dx > cfg.max_cluster_dhash_diameter:
                    merge_ok = False
                    reject_reason = "hash_diameter_exceeded"
                    break
                ncc_xy, ssim_xy = _pair_sim(x, y)
                if ncc_xy < worst_ncc:
                    worst_ncc = ncc_xy
                if ssim_xy < worst_ssim:
                    worst_ssim = ssim_xy
                if ncc_xy < cfg.min_cluster_ncc or ssim_xy < cfg.min_cluster_ssim:
                    merge_ok = False
                    reject_reason = "visual_similarity_below_cluster_floor"
                    break
            if not merge_ok:
                break

        if not merge_ok:
            blocked_chaining.append(
                {
                    "id_a": features[u].id_code,
                    "id_b": features[v].id_code,
                    "reason": reject_reason,
                    "worst_phash_dist": worst_p,
                    "worst_dhash_dist": worst_d,
                    "worst_ncc": round(worst_ncc, 4),
                    "worst_ssim": round(worst_ssim, 4),
                }
            )
            continue

        keep_id = min(ca, cb)
        drop_id = max(ca, cb)
        merged = sorted(clusters[keep_id] + clusters[drop_id])
        clusters[keep_id] = merged
        del clusters[drop_id]
        for m in merged:
            node_to_cluster[m] = keep_id

    return list(clusters.values()), blocked_chaining


def cluster_verified_duplicates(
    features: Sequence[ImageDedupFeature],
    config: DedupConfig | None = None,
    sensitivity_points: Sequence[tuple[float, float]] = (
        (0.85, 0.75),
        (0.88, 0.78),
        (0.90, 0.80),
        (0.92, 0.82),
        (0.95, 0.85),
    ),
) -> tuple[dict[str, str], dict[str, Any]]:
    """Run two-stage verified near-duplicate grouping and compute full diagnostics.

    Returns:
        ``(id_to_group, diagnostics)`` where ``id_to_group`` maps every ``id_code``
        to a deterministic ``dup_group_id`` (``grp_<min_member_id>``) and
        ``diagnostics`` contains exact/near group counts, group-size histogram,
        cluster diameters, blocked transitive-chaining edges, largest groups,
        conflicting-label groups, and threshold-sensitivity sweep results.
    """
    cfg = config or DedupConfig()
    sorted_features = sorted(features, key=lambda f: f.id_code)
    n = len(sorted_features)
    if n == 0:
        return {}, {
            "exact_duplicate_groups": 0,
            "exact_duplicate_images": 0,
            "multi_image_duplicate_groups": 0,
            "images_in_duplicate_groups": 0,
            "max_group_size": 0,
            "group_size_histogram": {},
            "stage1_candidate_pairs": 0,
            "stage2_verified_pairs": 0,
            "blocked_chaining_edge_count": 0,
            "blocked_chaining_examples": [],
            "max_cluster_phash_diameter": 0,
            "max_cluster_dhash_diameter": 0,
            "label_conflict_group_count": 0,
            "largest_groups": [],
            "label_conflict_groups_sample": [],
            "threshold_sensitivity": [],
        }

    # Exact SHA-256 summary
    sha_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, feat in enumerate(sorted_features):
        sha_buckets[feat.sha256].append(idx)
    exact_groups = [idxs for idxs in sha_buckets.values() if len(idxs) >= 2]

    # Stage 1: Vectorized dual-hash candidate pair scan (pHash AND dHash).
    phashes = np.array([f.phash for f in sorted_features], dtype=np.uint64)
    dhashes = np.array([f.dhash for f in sorted_features], dtype=np.uint64)
    p_bytes = phashes.view(np.uint8).reshape(n, 8)
    d_bytes = dhashes.view(np.uint8).reshape(n, 8)

    stage1_candidates: list[tuple[int, int, int, int, float, float]] = []
    sim_cache: dict[tuple[int, int], tuple[float, float]] = {}

    for i in range(n - 1):
        p_dists = _POPCOUNT_LUT[np.bitwise_xor(p_bytes[i + 1 :], p_bytes[i])].sum(axis=1)
        d_dists = _POPCOUNT_LUT[np.bitwise_xor(d_bytes[i + 1 :], d_bytes[i])].sum(axis=1)
        cand_offsets = np.nonzero(
            (p_dists <= cfg.max_phash_distance) & (d_dists <= cfg.max_dhash_distance)
        )[0]
        fi = sorted_features[i]
        for off in cand_offsets:
            j = i + 1 + int(off)
            fj = sorted_features[j]
            if fi.sha256 == fj.sha256:
                continue  # Already collapsed in exact SHA-256 cores
            ncc, ssim = compute_visual_similarity(
                fi.thumb_clahe, fi.thumb_mask, fj.thumb_clahe, fj.thumb_mask
            )
            sim_cache[(i, j)] = (ncc, ssim)
            stage1_candidates.append((i, j, int(p_dists[off]), int(d_dists[off]), ncc, ssim))

    # Stage 2: Visual similarity filter
    verified_edges = [
        edge for edge in stage1_candidates if edge[4] >= cfg.min_ncc and edge[5] >= cfg.min_ssim
    ]

    # Bounded-diameter complete-linkage clustering
    cluster_lists, blocked_chaining = _run_bounded_clustering(
        sorted_features, verified_edges, sim_cache, cfg
    )

    id_to_group: dict[str, str] = {}
    group_size_counter: Counter[int] = Counter()
    multi_group_details: list[dict[str, Any]] = []
    max_p_diam_overall = 0
    max_d_diam_overall = 0

    for members in cluster_lists:
        member_feats = [sorted_features[idx] for idx in members]
        member_ids = [f.id_code for f in member_feats]
        group_id = f"grp_{min(member_ids)}"
        for img_id in member_ids:
            id_to_group[img_id] = group_id

        size = len(members)
        group_size_counter[size] += 1
        if size < 2:
            continue

        # Compute exact intra-group diameters and minimum pairwise visual similarity.
        max_p_diam = 0
        max_d_diam = 0
        min_ncc = 1.0
        min_ssim = 1.0
        unique_shas = {f.sha256 for f in member_feats}
        is_exact_only = len(unique_shas) == 1

        for a_pos in range(size - 1):
            idx_a = members[a_pos]
            fa = sorted_features[idx_a]
            for b_pos in range(a_pos + 1, size):
                idx_b = members[b_pos]
                fb = sorted_features[idx_b]
                if fa.sha256 == fb.sha256:
                    continue
                pd = hamming_distance_int(fa.phash, fb.phash)
                dd = hamming_distance_int(fa.dhash, fb.dhash)
                key = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                if key not in sim_cache:
                    sim_cache[key] = compute_visual_similarity(
                        sorted_features[key[0]].thumb_clahe,
                        sorted_features[key[0]].thumb_mask,
                        sorted_features[key[1]].thumb_clahe,
                        sorted_features[key[1]].thumb_mask,
                    )
                ncc_ab, ssim_ab = sim_cache[key]
                max_p_diam = max(max_p_diam, pd)
                max_d_diam = max(max_d_diam, dd)
                min_ncc = min(min_ncc, ncc_ab)
                min_ssim = min(min_ssim, ssim_ab)

        max_p_diam_overall = max(max_p_diam_overall, max_p_diam)
        max_d_diam_overall = max(max_d_diam_overall, max_d_diam)
        grades = [f.diagnosis for f in member_feats]
        multi_group_details.append(
            {
                "dup_group_id": group_id,
                "size": size,
                "id_codes": member_ids,
                "grades": grades,
                "has_label_conflict": len(set(grades)) > 1,
                "is_exact_only": is_exact_only,
                "max_phash_diameter": max_p_diam,
                "max_dhash_diameter": max_d_diam,
                "min_ncc": round(min_ncc, 4),
                "min_ssim": round(min_ssim, 4),
            }
        )

    multi_group_details.sort(key=lambda g: (-g["size"], g["dup_group_id"]))
    conflict_groups = [g for g in multi_group_details if g["has_label_conflict"]]

    # Threshold sensitivity sweep over the already-computed Stage-1 candidates.
    sensitivity_rows: list[dict[str, Any]] = []
    for test_ncc, test_ssim in sensitivity_points:
        sub_edges = [e for e in stage1_candidates if e[4] >= test_ncc and e[5] >= test_ssim]
        sub_cfg = DedupConfig(
            border_threshold=cfg.border_threshold,
            min_crop_fraction=cfg.min_crop_fraction,
            thumb_size=cfg.thumb_size,
            hash_size=cfg.hash_size,
            phash_highfreq_factor=cfg.phash_highfreq_factor,
            max_phash_distance=cfg.max_phash_distance,
            max_dhash_distance=cfg.max_dhash_distance,
            min_ncc=test_ncc,
            min_ssim=test_ssim,
            max_cluster_phash_diameter=cfg.max_cluster_phash_diameter,
            max_cluster_dhash_diameter=cfg.max_cluster_dhash_diameter,
            min_cluster_ncc=min(cfg.min_cluster_ncc, test_ncc),
            min_cluster_ssim=min(cfg.min_cluster_ssim, test_ssim),
            max_cluster_size=cfg.max_cluster_size,
        )
        sub_clusters, sub_blocked = _run_bounded_clustering(
            sorted_features, sub_edges, sim_cache, sub_cfg
        )
        sub_multi = [c for c in sub_clusters if len(c) >= 2]
        sub_conflicts = sum(
            1 for c in sub_multi if len({sorted_features[idx].diagnosis for idx in c}) > 1
        )
        sensitivity_rows.append(
            {
                "min_ncc": test_ncc,
                "min_ssim": test_ssim,
                "verified_pairs": len(sub_edges),
                "multi_image_groups": len(sub_multi),
                "images_in_groups": sum(len(c) for c in sub_multi),
                "max_group_size": max((len(c) for c in sub_clusters), default=0),
                "label_conflict_groups": sub_conflicts,
                "blocked_chaining_edges": len(sub_blocked),
            }
        )

    diagnostics: dict[str, Any] = {
        "config": {
            "border_threshold": cfg.border_threshold,
            "thumb_size": cfg.thumb_size,
            "hash_size": cfg.hash_size,
            "max_phash_distance": cfg.max_phash_distance,
            "max_dhash_distance": cfg.max_dhash_distance,
            "min_ncc": cfg.min_ncc,
            "min_ssim": cfg.min_ssim,
            "max_cluster_phash_diameter": cfg.max_cluster_phash_diameter,
            "max_cluster_dhash_diameter": cfg.max_cluster_dhash_diameter,
            "min_cluster_ncc": cfg.min_cluster_ncc,
            "min_cluster_ssim": cfg.min_cluster_ssim,
            "max_cluster_size": cfg.max_cluster_size,
        },
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_images": sum(len(g) for g in exact_groups),
        "stage1_candidate_pairs": len(stage1_candidates),
        "stage2_verified_pairs": len(verified_edges),
        "multi_image_duplicate_groups": len(multi_group_details),
        "images_in_duplicate_groups": sum(g["size"] for g in multi_group_details),
        "max_group_size": max(group_size_counter.keys(), default=0),
        "group_size_histogram": {str(k): group_size_counter[k] for k in sorted(group_size_counter)},
        "max_cluster_phash_diameter": max_p_diam_overall,
        "max_cluster_dhash_diameter": max_d_diam_overall,
        "blocked_chaining_edge_count": len(blocked_chaining),
        "blocked_chaining_examples": blocked_chaining[:20],
        "label_conflict_group_count": len(conflict_groups),
        "largest_groups": multi_group_details[:15],
        "label_conflict_groups_sample": conflict_groups[:20],
        "threshold_sensitivity": sensitivity_rows,
    }
    return id_to_group, diagnostics
