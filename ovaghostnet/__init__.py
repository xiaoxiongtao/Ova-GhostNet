"""Ova-GhostNet: lightweight ovarian ultrasound image classification.

The package intentionally keeps ``__init__`` free of heavy imports so that
lightweight utilities (dataset de-duplication, splitting, config handling) can
be used in environments where PyTorch is not installed.
"""

from __future__ import annotations

import os

# Cap the BLAS thread pools *before* NumPy/SciPy/PyTorch are imported.
# OpenBLAS (NumPy/SciPy) and MKL (PyTorch) size their per-process pools from
# the logical core count, and each thread reserves tens of MB of scratch
# buffers: on a 20-thread CPU every DataLoader worker (a separate process on
# Windows) committed ~1.1 GB before loading a single image.  Training keeps the
# train/val workers alive (persistent_workers), so spawning the test workers
# pushed the commit charge past the system limit and OpenBLAS aborted with
# "Memory allocation still failed after 10 retries".
# Image loading and the metrics computed here do not benefit from parallel
# BLAS; override these variables externally if a workload really needs it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

__version__ = "0.1.0"
