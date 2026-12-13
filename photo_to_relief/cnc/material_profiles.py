"""Stock material and machine configuration.

Stock thickness describes the raw board. It is independent of the model's relief
height and base thickness, which live in
:class:`photo_to_relief.core.configuration.parameters.ReliefParameters`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from photo_to_relief.core.configuration.serialization import from_plain, to_plain
from photo_to_relief.core.errors import ParameterError


class ToolType(str, Enum):
    BALL_NOSE = "ball nose"
    FLAT_END = "flat end"
    V_BIT = "v-bit"
    TAPERED_BALL = "tapered ball nose"


@dataclass(frozen=True)
class MaterialProfile:
    """Board, machine and finishing tool. All lengths in millimetres."""

    name: str = "MDF"
    machine_type: str = "3-axis CNC router"
    #: Thickness of the raw board.
    stock_thickness_mm: float = 36.0
    #: Deepest cut allowed below the top face of the stock.
    max_machining_depth_mm: float = 30.0
    #: Material that must remain between the deepest cut and the back of the board.
    min_remaining_thickness_mm: float = 6.0
    #: Extra caution band on top of the minimum remaining thickness (warning, not error).
    safe_margin_mm: float = 1.0
    #: Finishing tool diameter.
    tool_diameter_mm: float = 3.0
    tool_type: ToolType = ToolType.BALL_NOSE
    #: Smallest feature the user considers producible. ``None`` = tool diameter.
    min_detail_mm: float | None = None

    @property
    def effective_min_detail_mm(self) -> float:
        return self.tool_diameter_mm if self.min_detail_mm is None else self.min_detail_mm

    def problems(self) -> list[str]:
        found: list[str] = []
        for name in ("stock_thickness_mm", "max_machining_depth_mm", "tool_diameter_mm"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                found.append(f"{name} must be a positive number of millimetres (got {value}).")
        for name in ("min_remaining_thickness_mm", "safe_margin_mm"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                found.append(f"{name} must be zero or positive (got {value}).")
        if self.min_detail_mm is not None and not (
            math.isfinite(self.min_detail_mm) and self.min_detail_mm > 0.0
        ):
            found.append(f"min_detail_mm must be positive when set (got {self.min_detail_mm}).")
        if not self.name.strip():
            found.append("The material needs a name.")
        return found

    def validate(self) -> None:
        found = self.problems()
        if found:
            raise ParameterError("Invalid material profile:\n- " + "\n- ".join(found))

    def with_changes(self, **changes: Any) -> MaterialProfile:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    @classmethod
    def from_dict(cls, data: Any) -> MaterialProfile:
        return from_plain(cls, data)


#: Default profile: 36 mm MDF on a 3-axis router.
MDF_36 = MaterialProfile()

BUILTIN_PROFILES: dict[str, MaterialProfile] = {
    "MDF 36 mm": MDF_36,
    "MDF 18 mm": MaterialProfile(
        stock_thickness_mm=18.0, max_machining_depth_mm=14.0, min_remaining_thickness_mm=4.0
    ),
    "MDF 25 mm": MaterialProfile(
        stock_thickness_mm=25.0, max_machining_depth_mm=20.0, min_remaining_thickness_mm=5.0
    ),
}
