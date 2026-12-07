"""Errors raised by the model layer (kept independent from the web framework)."""
from __future__ import annotations


class ModelError(Exception):
    """Base class for model-layer failures."""


class ModelUnavailableError(ModelError):
    """Raised when trained weights are missing or cannot be loaded."""


class InferenceError(ModelError):
    """Raised when a model fails while processing an image."""


class UnsupportedImageError(ModelError):
    """Raised when an image cannot be interpreted by the pipeline."""
