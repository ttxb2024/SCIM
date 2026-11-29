"""Sparse Conditional Interaction Modeling."""

from .config import SCIMConfig
from .model.scim import SCIM, SCIMOutput

__all__ = ["SCIM", "SCIMConfig", "SCIMOutput"]

