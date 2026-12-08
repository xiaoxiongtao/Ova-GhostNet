"""Ova-GhostNet: lightweight ovarian ultrasound image classification.

The package intentionally keeps ``__init__`` free of heavy imports so that
lightweight utilities (dataset de-duplication, splitting, config handling) can
be used in environments where PyTorch is not installed.
"""

__version__ = "0.1.0"
