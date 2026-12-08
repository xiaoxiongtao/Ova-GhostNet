"""Dataset fingerprinting, preparation, and metadata utilities.

Data-loading and preprocessing modules are imported explicitly by training
code, keeping this package torch-free for dataset preparation.
"""

from .dedup import (
    ImageRecord,
    clusters_from_pairs,
    dedup_exact,
    find_near_pairs,
    find_split_leakage,
    md5_file,
    phash_file,
    scan_records,
    split_records,
)
from .prepare import load_manifest, manifest_summary, prepare_dataset

__all__ = [
    "ImageRecord",
    "clusters_from_pairs",
    "dedup_exact",
    "find_near_pairs",
    "find_split_leakage",
    "load_manifest",
    "manifest_summary",
    "md5_file",
    "phash_file",
    "prepare_dataset",
    "scan_records",
    "split_records",
]
