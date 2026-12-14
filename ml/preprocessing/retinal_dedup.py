"""Conservative retinal duplicate detection.

Exact SHA-256 matches are definitive duplicates. Perceptual hashes only generate
candidates; a candidate is grouped only after high thumbnail correlation.
Near-duplicate components use complete-linkage merging to prevent transitive
single-linkage chains from creating oversized groups.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import cv2
import numpy as np

from ml.preprocessing.fundus import crop_black_borders


def retinal_signature(image_rgb: np.ndarray, size: int = 64) -> tuple[int, int, np.ndarray]:
    """Return dHash, pHash and normalized cropped-retina thumbnail."""
    cropped = crop_black_borders(image_rgb)
    gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
    thumb = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    normalized = cv2.equalizeHist(thumb)

    # dHash: 8x8 horizontal gradients.
    small = cv2.resize(normalized, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = 0
    for bit, value in enumerate((small[:, 1:] > small[:, :-1]).flatten()):
        dhash |= int(value) << bit

    # pHash: low-frequency 8x8 DCT coefficients.
    dct_input = cv2.resize(normalized, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(dct_input)[:8, :8]
    values = dct.flatten()[1:]
    median = float(np.median(values))
    phash = 0
    for bit, value in enumerate(values > median):
        phash |= int(value) << bit
    return dhash, phash, normalized


def _hamming(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def build_verified_duplicate_groups(
    id_to_sha256: dict[str, str],
    id_to_signature: dict[str, tuple[int, int, np.ndarray]],
    dhash_threshold: int = 4,
    phash_threshold: int = 6,
    correlation_threshold: float = 0.985,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Group exact copies and visually verified near copies conservatively.

    Candidate generation uses either perceptual hash. Verification uses
    normalized cross-correlation of cropped/equalized retinal thumbnails.
    Complete-linkage merging requires every cross-component pair to verify.
    """
    ids = sorted(id_to_sha256)
    parent = {key: key for key in ids}
    members = {key: {key} for key in ids}
    verified_pairs: set[tuple[str, str]] = set()
    candidate_count = 0
    rejected_count = 0

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def merge_exact(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            keep, drop = sorted((ra, rb))
            parent[drop] = keep
            members[keep] |= members.pop(drop)

    # SHA-256 is definitive; group exact duplicates first.
    sha_first: dict[str, str] = {}
    for key in ids:
        sha = id_to_sha256[key]
        if sha in sha_first:
            merge_exact(sha_first[sha], key)
        else:
            sha_first[sha] = key

    for i, a in enumerate(ids):
        da, pa, ta = id_to_signature[a]
        for b in ids[i + 1:]:
            db, pb, tb = id_to_signature[b]
            if _hamming(da, db) > dhash_threshold and _hamming(pa, pb) > phash_threshold:
                continue
            candidate_count += 1
            x = ta.astype(np.float32).ravel()
            y = tb.astype(np.float32).ravel()
            x -= x.mean()
            y -= y.mean()
            denom = float(np.linalg.norm(x) * np.linalg.norm(y))
            corr = float(np.dot(x, y) / denom) if denom > 1e-8 else 0.0
            if corr >= correlation_threshold:
                verified_pairs.add((a, b))
            else:
                rejected_count += 1

    # Complete-linkage merge: no transitive chaining through a weak bridge.
    for a, b in sorted(verified_pairs):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        cross_pairs = {
            tuple(sorted((x, y)))
            for x in members[ra] for y in members[rb]
        }
        if all(pair in verified_pairs for pair in cross_pairs):
            keep, drop = sorted((ra, rb))
            parent[drop] = keep
            members[keep] |= members.pop(drop)

    groups: dict[str, str] = {}
    for root in list(members):
        group_id = f"grp_{min(members[root])}"
        for key in members[root]:
            groups[key] = group_id

    multi = defaultdict(list)
    for key, group_id in groups.items():
        multi[group_id].append(key)
    multi = {k: sorted(v) for k, v in multi.items() if len(v) > 1}
    return groups, {
        "candidate_pair_count": candidate_count,
        "verified_near_pair_count": len(verified_pairs),
        "rejected_candidate_pair_count": rejected_count,
        "correlation_threshold": correlation_threshold,
        "dhash_threshold": dhash_threshold,
        "phash_threshold": phash_threshold,
        "near_duplicate_groups": multi,
        "near_duplicate_group_count": len(multi),
        "largest_group_size": max((len(v) for v in multi.values()), default=1),
        "policy": "SHA-256 exact + pHash/dHash candidates + thumbnail correlation + complete-linkage",
        "threshold_status": "provisional; must be inspected on real APTOS candidate pairs",
    }
}
