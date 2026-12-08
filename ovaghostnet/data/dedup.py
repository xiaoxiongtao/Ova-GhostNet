"""Dataset fingerprinting, de-duplication, and leakage-safe splitting.

The pipeline is intentionally dependency-light (Pillow + SciPy) so it can run
on a laptop or a data-preparation node without a GPU.

Duplicate policy
----------------
1. Exact byte-level duplicates are removed with MD5 (kept: first in sorted
   order). Files with the same MD5 but different class labels are reported as
   label conflicts.
2. Near-duplicates are detected with a perceptual hash (pHash, 64-bit DCT) and
   grouped into clusters. Whole clusters are assigned to the same split, so a
   resized/recompressed copy cannot leak across train/val/test.
3. Any near-duplicate pair that still lands in different splits is reported by
   :func:`find_split_leakage` (cross-class pairs are label-quality warnings,
   not split leakage).
"""

from __future__ import annotations

import hashlib
import random
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image
from scipy.fftpack import dct

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class ImageRecord:
    path: Path
    class_name: str
    md5: str
    phash: int
    width: int
    height: int


@dataclass
class ExactDedupResult:
    unique: list[ImageRecord]
    duplicates: list[tuple[ImageRecord, ImageRecord]] = field(default_factory=list)
    class_conflicts: list[tuple[ImageRecord, ImageRecord]] = field(default_factory=list)


def md5_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _phash_from_pil(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    image_size = hash_size * highfreq_factor
    grayscale = image.convert("L").resize(
        (image_size, image_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(grayscale, dtype=np.float32)
    coefficients = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low_frequency = coefficients[:hash_size, :hash_size].flatten()
    # The DC coefficient encodes brightness only; compare AC coefficients.
    median = np.median(low_frequency[1:])
    value = 0
    for bit in low_frequency > median:
        value = (value << 1) | int(bool(bit))
    return value


def phash_file(path: str | Path, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    with Image.open(path) as image:
        return _phash_from_pil(image, hash_size, highfreq_factor)


def phash_to_hex(value: int) -> str:
    return f"{value:016x}"


def hamming(a: int, b: int) -> int:
    difference = a ^ b
    try:
        return difference.bit_count()
    except AttributeError:  # pragma: no cover - Python < 3.8
        return bin(difference).count("1")


def list_class_files(raw_root: str | Path, class_names: Sequence[str]) -> dict[str, list[Path]]:
    raw_root = Path(raw_root)
    files: dict[str, list[Path]] = {}
    for class_name in class_names:
        class_dir = raw_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}. "
                f"Expected folders {list(class_names)} under {raw_root}."
            )
        files[class_name] = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return files


def scan_records(
    raw_root: str | Path,
    class_names: Sequence[str],
    show_progress: bool = False,
    on_error: Callable[[Path, Exception], None] | None = None,
) -> list[ImageRecord]:
    """Compute MD5, pHash, and original size for every image."""
    files = list_class_files(raw_root, class_names)
    total = sum(len(paths) for paths in files.values())
    progress = None
    if show_progress:
        try:
            from tqdm import tqdm

            progress = tqdm(total=total, desc="Fingerprinting images", unit="img")
        except ImportError:  # pragma: no cover
            progress = None

    records: list[ImageRecord] = []
    for class_name in class_names:
        for path in files[class_name]:
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    phash = _phash_from_pil(image)
                records.append(
                    ImageRecord(
                        path=path,
                        class_name=class_name,
                        md5=md5_file(path),
                        phash=phash,
                        width=width,
                        height=height,
                    )
                )
            except Exception as error:  # unreadable/corrupt file
                if on_error is not None:
                    on_error(path, error)
            finally:
                if progress is not None:
                    progress.update(1)
    if progress is not None:
        progress.close()
    return records


def dedup_exact(records: Sequence[ImageRecord]) -> ExactDedupResult:
    """Remove exact duplicates globally, flagging cross-class conflicts."""
    seen: dict[str, ImageRecord] = {}
    duplicates: list[tuple[ImageRecord, ImageRecord]] = []
    conflicts: list[tuple[ImageRecord, ImageRecord]] = []
    unique: list[ImageRecord] = []

    for record in sorted(records, key=lambda item: (item.class_name, str(item.path))):
        kept = seen.get(record.md5)
        if kept is None:
            seen[record.md5] = record
            unique.append(record)
        elif kept.class_name == record.class_name:
            duplicates.append((kept, record))
        else:
            conflicts.append((kept, record))
    return ExactDedupResult(unique, duplicates, conflicts)


def _band_count_for_threshold(threshold: int) -> int:
    for bands in (8, 16, 32, 64):
        if bands > threshold:
            return bands
    raise ValueError("pHash threshold must be smaller than 64 bits.")


def find_near_pairs(
    records: Sequence[ImageRecord],
    threshold: int,
    max_pairs: int | None = None,
) -> list[tuple[int, int, int]]:
    """Return all pairs with Hamming distance ``<= threshold``.

    Banded indexing avoids an O(n^2) scan: with ``b`` bands and a threshold
    below ``b``, two hashes within the threshold necessarily share at least one
    identical band.
    """
    if not 0 <= threshold < 64:
        raise ValueError("pHash threshold must be in [0, 64).")
    bands = _band_count_for_threshold(threshold)
    band_bits = 64 // bands
    mask = (1 << band_bits) - 1

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        for band in range(bands):
            value = (record.phash >> (band * band_bits)) & mask
            buckets[(band, value)].append(index)

    checked: set[int] = set()
    pairs: list[tuple[int, int, int]] = []
    n = len(records)
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for position, i in enumerate(indices):
            for j in indices[position + 1 :]:
                left, right = (i, j) if i < j else (j, i)
                key = left * n + right
                if key in checked:
                    continue
                checked.add(key)
                distance = hamming(records[left].phash, records[right].phash)
                if distance <= threshold:
                    pairs.append((left, right, distance))
                    if max_pairs is not None and len(pairs) >= max_pairs:
                        return pairs
    return pairs


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def clusters_from_pairs(
    records: Sequence[ImageRecord],
    pairs: Iterable[tuple[int, int, int]],
) -> tuple[list[list[int]], list[tuple[int, int, int]]]:
    """Group same-class near-duplicates; return cross-class pairs separately."""
    union_find = _UnionFind(len(records))
    cross_class: list[tuple[int, int, int]] = []
    for left, right, distance in pairs:
        if records[left].class_name == records[right].class_name:
            union_find.union(left, right)
        else:
            cross_class.append((left, right, distance))

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[union_find.find(index)].append(index)
    clusters = sorted(groups.values(), key=lambda cluster: cluster[0])
    return clusters, cross_class


def split_records(
    records: Sequence[ImageRecord],
    clusters: Sequence[Sequence[int]],
    ratios: dict[str, float],
    seed: int = 42,
) -> tuple[dict[int, str], dict[str, dict[str, int]]]:
    """Assign whole clusters to train/val/test, stratified by class.

    Cluster assignment is deterministic for a given seed; class counts are
    returned for logging and for the run summary.
    """
    split_names = list(ratios)
    if abs(sum(float(value) for value in ratios.values()) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    assignment: dict[int, str] = {}
    report: dict[str, dict[str, int]] = {}

    clusters_by_class: dict[str, list[list[int]]] = defaultdict(list)
    for cluster in clusters:
        class_name = records[cluster[0]].class_name
        clusters_by_class[class_name].append(list(cluster))

    for class_name, class_clusters in clusters_by_class.items():
        rng = random.Random(seed + zlib.crc32(class_name.encode("utf-8")))
        class_clusters = [list(cluster) for cluster in class_clusters]
        rng.shuffle(class_clusters)

        total = sum(len(cluster) for cluster in class_clusters)
        targets = {name: total * float(ratios[name]) for name in split_names}
        assigned = {name: 0 for name in split_names}
        members: dict[str, list[int]] = {name: [] for name in split_names}
        cluster_split: dict[int, str] = {}

        for cluster_id, cluster in enumerate(class_clusters):
            # Greedy deficit balancing keeps splits close to the target ratio.
            split = max(split_names, key=lambda name: targets[name] - assigned[name])
            cluster_split[cluster_id] = split
            members[split].append(cluster_id)
            assigned[split] += len(cluster)

        # Guarantee a non-empty val/test split whenever the class has enough
        # independent clusters; move the smallest cluster from the richest split.
        if len(class_clusters) >= len(split_names):
            for target_split in split_names:
                if assigned[target_split] > 0:
                    continue
                donors = [
                    name
                    for name in split_names
                    if name != target_split and len(members[name]) > 1
                ]
                if not donors:
                    continue
                donor = max(donors, key=lambda name: len(members[name]))
                moving = min(
                    members[donor],
                    key=lambda cluster_id: len(class_clusters[cluster_id]),
                )
                members[donor].remove(moving)
                members[target_split].append(moving)
                cluster_split[moving] = target_split
                size = len(class_clusters[moving])
                assigned[donor] -= size
                assigned[target_split] += size

        for cluster_id, cluster in enumerate(class_clusters):
            split = cluster_split[cluster_id]
            for index in cluster:
                assignment[index] = split

        report[class_name] = {
            name: sum(len(class_clusters[cid]) for cid in members[name])
            for name in split_names
        }

    return assignment, report


def find_split_leakage(
    records: Sequence[ImageRecord],
    assignment: dict[int, str],
    pairs: Iterable[tuple[int, int, int]],
) -> list[dict[str, object]]:
    """Report near-duplicate pairs assigned to different splits."""
    leakage: list[dict[str, object]] = []
    for left, right, distance in pairs:
        split_left = assignment.get(left)
        split_right = assignment.get(right)
        if split_left is None or split_right is None or split_left == split_right:
            continue
        leakage.append(
            {
                "left": str(records[left].path),
                "right": str(records[right].path),
                "left_split": split_left,
                "right_split": split_right,
                "left_class": records[left].class_name,
                "right_class": records[right].class_name,
                "distance": distance,
                "cross_class": records[left].class_name != records[right].class_name,
            }
        )
    return leakage


def cluster_size_histogram(clusters: Sequence[Sequence[int]]) -> dict[str, int]:
    sizes = [len(cluster) for cluster in clusters]
    return {
        "clusters": len(sizes),
        "images_in_clusters": sum(sizes),
        "singletons": sum(1 for size in sizes if size == 1),
        "max_cluster_size": max(sizes) if sizes else 0,
        "clusters_gt_2": sum(1 for size in sizes if size > 2),
    }
