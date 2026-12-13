"""Progress reporting and cooperative cancellation.

Long-running engine functions accept a :class:`TaskContext`. They call
``ctx.report(fraction, message)`` at stage boundaries and inside chunk loops, and
``ctx.check_cancelled()`` wherever stopping is safe. The engine has no dependency on
Qt: the UI supplies a context whose callback emits a signal.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from photo_to_relief.core.errors import OperationCancelled

#: ``callback(fraction, message)`` with ``fraction`` in ``[0, 1]``.
ProgressCallback = Callable[[float, str], None]


class CancellationToken:
    """Thread-safe flag that a worker polls to find out it should stop."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise OperationCancelled("Operation cancelled by the user.")


class TaskContext:
    """Progress sink plus cancellation token for one operation.

    ``subrange`` maps a child's ``0..1`` progress onto a slice of the parent's range,
    so nested stages report one continuous fraction.
    """

    __slots__ = ("_callback", "_token", "_start", "_span")

    def __init__(
        self,
        callback: ProgressCallback | None = None,
        token: CancellationToken | None = None,
        *,
        _start: float = 0.0,
        _span: float = 1.0,
    ) -> None:
        self._callback = callback
        self._token = token if token is not None else CancellationToken()
        self._start = _start
        self._span = _span

    @property
    def token(self) -> CancellationToken:
        return self._token

    def report(self, fraction: float, message: str = "") -> None:
        """Report progress of this (sub)task and honour a pending cancellation."""
        self._token.raise_if_cancelled()
        if self._callback is not None:
            clamped = 0.0 if fraction < 0.0 else 1.0 if fraction > 1.0 else float(fraction)
            self._callback(self._start + clamped * self._span, message)

    def check_cancelled(self) -> None:
        self._token.raise_if_cancelled()

    def subrange(self, start: float, end: float) -> TaskContext:
        """Return a context whose ``0..1`` maps to ``start..end`` of this one."""
        if not 0.0 <= start <= end <= 1.0:
            raise ValueError(f"Invalid progress subrange: {start}..{end}")
        return TaskContext(
            self._callback,
            self._token,
            _start=self._start + start * self._span,
            _span=(end - start) * self._span,
        )


def null_context() -> TaskContext:
    """A context that reports nowhere and is never cancelled."""
    return TaskContext()
