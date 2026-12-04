"""Request-scoped CPU/GPU spans with delayed device-time readout."""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import NewType, Protocol

SpanId = NewType("SpanId", int)
Nanoseconds = NewType("Nanoseconds", int)
Milliseconds = NewType("Milliseconds", float)


class AnnotationBackend(Protocol):
    """Context-manager contract implemented by pip NVTX and the test backend."""

    def annotate(self, label: str) -> AbstractContextManager[None]:
        """Bracket one CPU-side launch interval."""
        ...


class DeviceInterval(Protocol):
    """Record device events now; read them only after caller synchronization."""

    def start(self) -> None:
        """Record the start event on the operation's current CUDA stream."""
        ...

    def finish(self) -> None:
        """Record the end event without synchronizing."""
        ...

    def elapsed_ms(self) -> float:
        """Read completed device events; never silently perform synchronization."""
        ...


class ActiveSpansError(RuntimeError):
    """An export was attempted while request spans were still open."""

    def __init__(self, count: int) -> None:
        """Retain the active interval count for structured error reporting."""
        self.count: int = count
        super().__init__(f"Cannot collect with {count} active spans")


@dataclass(frozen=True, slots=True)
class SpanRecord:
    """One interval; parent and child durations are not additive."""

    span_id: SpanId
    parent_id: SpanId | None
    label: str
    start_ns: Nanoseconds
    end_ns: Nanoseconds
    failed: bool
    gpu_ms: Milliseconds | None = None


@dataclass(frozen=True, slots=True)
class PendingSpan:
    """A closed CPU interval with an optional deferred device measurement."""

    record: SpanRecord
    device: DeviceInterval | None


class Recorder:
    """Accumulate ordered spans in one request's synchronous Python thread."""

    def __init__(
        self,
        backend: AnnotationBackend,
        now_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        """Create independent state for one synchronous request thread."""
        self._backend: AnnotationBackend = backend
        self._now_ns: Callable[[], int] = now_ns
        self._next_id: int = 0
        self._stack: list[SpanId] = []
        self._pending: list[PendingSpan] = []

    @contextmanager
    def span(
        self,
        label: str,
        *,
        device: DeviceInterval | None = None,
    ) -> Generator[None, None, None]:
        """Keep the annotation balanced even when the observed call raises."""
        span_id = SpanId(self._next_id)
        self._next_id += 1
        parent_id = self._stack[-1] if self._stack else None
        start_ns = Nanoseconds(self._now_ns())
        self._stack.append(span_id)
        completed = False
        try:
            with self._backend.annotate(label):
                if device is not None:
                    device.start()
                try:
                    yield
                finally:
                    if device is not None:
                        device.finish()
            completed = True
        finally:
            end_ns = Nanoseconds(self._now_ns())
            _ = self._stack.pop()
            self._pending.append(
                PendingSpan(
                    SpanRecord(
                        span_id,
                        parent_id,
                        label,
                        start_ns,
                        end_ns,
                        failed=not completed,
                    ),
                    device,
                ),
            )

    def collect(self) -> tuple[SpanRecord, ...]:
        """Read closed spans after caller synchronization; failed GPU time is absent."""
        if self._stack:
            raise ActiveSpansError(len(self._stack))
        records: list[SpanRecord] = []
        for pending in sorted(self._pending, key=lambda span: span.record.span_id):
            gpu_ms = None
            if pending.device is not None and not pending.record.failed:
                gpu_ms = Milliseconds(pending.device.elapsed_ms())
            records.append(replace(pending.record, gpu_ms=gpu_ms))
        return tuple(records)
