"""Test 10: large inputs, memory, processing time, cancellation.

Run with ``pytest -m slow``. Budgets are generous upper bounds meant to catch
regressions by an order of magnitude, not to benchmark a particular machine.
"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest
from support import field, random_heights

from photo_to_relief.core.configuration.parameters import GeometryMode, ReliefParameters
from photo_to_relief.core.errors import OperationCancelled
from photo_to_relief.core.progress import CancellationToken, TaskContext
from photo_to_relief.exporters.verification import VerificationLevel
from photo_to_relief.geometry.relief_builder import build_relief
from photo_to_relief.geometry.resolution import plan_resolution
from photo_to_relief.pipeline.relief_pipeline import export_stl, generate_relief

SIZE = 2048  # 4.2 million vertices, 8.4 million triangles


def cancelling_context(threshold: float) -> tuple[TaskContext, dict[str, float]]:
    token = CancellationToken()
    state = {"cancelled_at": 0.0}

    def callback(fraction: float, message: str) -> None:
        if fraction >= threshold and not token.cancelled:
            state["cancelled_at"] = time.perf_counter()
            token.cancel()

    return TaskContext(callback, token), state


def test_cancellation_stops_generation_quickly():
    """Fast variant, runs in the default suite."""
    ctx, state = cancelling_context(0.2)
    with pytest.raises(OperationCancelled):
        generate_relief(field(random_heights(300, 300)), ReliefParameters(width_mm=100.0), ctx=ctx)
    assert time.perf_counter() - state["cancelled_at"] < 2.0


@pytest.mark.slow
def test_10_large_height_map_end_to_end(tmp_path):
    heights = random_heights(SIZE, SIZE)
    params = ReliefParameters(width_mm=600.0, mode=GeometryMode.SOLID, relief_height_mm=12.0)
    plan = plan_resolution(SIZE, SIZE, 600.0, 600.0, params)

    tracemalloc.start()
    started = time.perf_counter()
    result = generate_relief(field(heights), params)
    generate_seconds = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    mesh = result.model.mesh
    assert mesh.n_faces == plan.triangle_count == 2 * (SIZE - 1) ** 2 + 3 * (4 * SIZE - 4)
    assert mesh.n_vertices == plan.vertex_count
    assert result.inspection.mesh.is_valid and result.inspection.mesh.is_manifold is True
    assert result.inspection.mesh.unchecked == []
    assert tuple(mesh.dimensions()) == (600.0, 600.0, 36.0)
    assert peak <= plan.working_bytes, (
        f"peak {peak / 2**20:.0f} MiB exceeds the planned {plan.working_bytes / 2**20:.0f} MiB")
    assert generate_seconds < 180.0

    tracemalloc.start()
    started = time.perf_counter()
    export = export_stl(result, tmp_path / "large.stl", level=VerificationLevel.FULL)
    export_seconds = time.perf_counter() - started
    _, export_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert export.verified, "\n".join(export.summary_lines())
    assert export.write.file_bytes == plan.stl_bytes
    assert export_seconds < 240.0
    # The model was allocated before this trace started, so add it back.
    assert plan.mesh_bytes + export_peak <= plan.working_bytes, (
        f"export peak {(plan.mesh_bytes + export_peak) / 2**20:.0f} MiB exceeds the planned "
        f"{plan.working_bytes / 2**20:.0f} MiB: the memory guard would be too optimistic")
    print(f"\n{SIZE}x{SIZE}: {mesh.n_faces:,} triangles, generate+inspect {generate_seconds:.1f} s "
          f"(peak {peak / 2**20:.0f} MiB), export+verify {export_seconds:.1f} s "
          f"(peak {(plan.mesh_bytes + export_peak) / 2**20:.0f} MiB), "
          f"planned {plan.working_bytes / 2**20:.0f} MiB, STL {export.write.file_bytes / 2**20:.0f} MiB")


@pytest.mark.slow
@pytest.mark.parametrize("threshold", [0.1, 0.3, 0.6, 0.9])
def test_10_cancellation_of_a_large_job(threshold, tmp_path):
    ctx, state = cancelling_context(threshold)
    with pytest.raises(OperationCancelled):
        result = generate_relief(field(random_heights(SIZE, SIZE)), ReliefParameters(width_mm=600.0), ctx=ctx)
        export_stl(result, tmp_path / "never.stl", ctx=ctx)
    assert time.perf_counter() - state["cancelled_at"] < 20.0, "cancellation took too long"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_10_cancelled_large_export_leaves_no_file(tmp_path):
    result = generate_relief(field(random_heights(1024, 1024)), ReliefParameters(width_mm=300.0))
    ctx, _ = cancelling_context(0.2)
    with pytest.raises(OperationCancelled):
        export_stl(result, tmp_path / "cancelled.stl", ctx=ctx)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_10_large_float32_input_is_not_copied_needlessly():
    """A float32 height map in 0..1 is used as it is: normalisation returns the same array."""
    heights = np.random.default_rng(0).random((SIZE, SIZE), dtype=np.float32)
    source = field(heights)
    assert source.normalized() is source.data
    tracemalloc.start()
    model = build_relief(source, ReliefParameters(width_mm=500.0))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak <= model.plan.mesh_bytes * 2.0
