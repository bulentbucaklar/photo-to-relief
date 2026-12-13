"""Material configuration and CNC-oriented checks."""

from photo_to_relief.cnc.material_profiles import BUILTIN_PROFILES, MDF_36, MaterialProfile, ToolType
from photo_to_relief.cnc.validation import CncFinding, CncReport, check_material_limits

__all__ = [
    "BUILTIN_PROFILES",
    "MDF_36",
    "CncFinding",
    "CncReport",
    "MaterialProfile",
    "ToolType",
    "check_material_limits",
]
