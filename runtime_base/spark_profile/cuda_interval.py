"""Non-blocking event timings, separate from framework-specific construction."""

from dataclasses import dataclass
from typing import Protocol, Self


class CudaEvent(Protocol):
    """The timing-only subset of a native torch.cuda.Event."""

    def record(self) -> None:
        """Enqueue the event on the current stream without blocking."""
        ...

    def query(self) -> bool:
        """Check completion without waiting for the device."""
        ...

    def elapsed_time(self, end_event: Self) -> float:
        """Return the native elapsed time in milliseconds."""
        ...


class DeviceEventsPendingError(RuntimeError):
    """The caller attempted to read timings before event completion."""


@dataclass(frozen=True, slots=True)
class CudaInterval[EventT: CudaEvent]:
    """Pair events on the observed stream; never introduce synchronization."""

    begin: EventT
    end: EventT

    def start(self) -> None:
        """Enqueue the interval's start event."""
        self.begin.record()

    def finish(self) -> None:
        """Enqueue the interval's end event."""
        self.end.record()

    def elapsed_ms(self) -> float:
        """Reject incomplete device work, then read native milliseconds."""
        if not self.begin.query() or not self.end.query():
            raise DeviceEventsPendingError
        return self.begin.elapsed_time(self.end)
