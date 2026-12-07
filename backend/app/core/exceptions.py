"""Custom exceptions used across the application."""
from __future__ import annotations


class AppError(Exception):
    """Base class for application errors."""

    status_code = 400

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


class ValidationError(AppError):
    status_code = 422


class NotFoundError(AppError):
    status_code = 404


class UnsupportedImageError(AppError):
    status_code = 415


class ModelUnavailableError(AppError):
    """Raised when trained model weights are missing or cannot be loaded."""
    status_code = 503


class InferenceError(AppError):
    status_code = 500
