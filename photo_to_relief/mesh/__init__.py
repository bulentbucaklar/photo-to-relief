"""Mesh analysis, validation and explicit repair."""

from photo_to_relief.mesh.validation import (
    CheckResult,
    CheckStatus,
    MeshIssue,
    MeshValidationReport,
    Severity,
    validate_mesh,
)

__all__ = [
    "CheckResult",
    "CheckStatus",
    "MeshIssue",
    "MeshValidationReport",
    "Severity",
    "validate_mesh",
]
