"""Transparent request-scoped wrappers for native pipeline call sites."""

from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import override

from spark_profile.recording import AnnotationBackend, DeviceInterval, Recorder


@dataclass(frozen=True, slots=True)
class NestedRequestError(RuntimeError):
    """A request tried to replace an active request's observation state."""

    label: str

    @override
    def __str__(self) -> str:
        return f"Cannot nest request {self.label!r} within an active request"


class Observer:
    """Own mutable request association and per-label counters in one thread."""

    def __init__(
        self,
        backend: AnnotationBackend,
        device_interval: Callable[[], DeviceInterval] | None = None,
    ) -> None:
        """Prepare wrappers independently from any model or CUDA framework."""
        self._backend: AnnotationBackend = backend
        self._device_interval: Callable[[], DeviceInterval] | None = device_interval
        self._current: Recorder | None = None
        self._calls: dict[str, int] = {}

    @contextmanager
    def request(self, label: str) -> Generator[Recorder, None, None]:
        """Observe a synchronous request; its native final sync covers child events."""
        if self._current is not None:
            raise NestedRequestError(label)
        recorder = Recorder(self._backend)
        self._current = recorder
        self._calls = {}
        try:
            # CPU-only parent: adding its end event after the native final sync
            # would require an extra synchronization solely for instrumentation.
            with recorder.span(label):
                yield recorder
        finally:
            self._current = None

    @contextmanager
    def iterations[T](
        self,
        label: str,
        values: Iterable[T],
    ) -> Generator[Iterator[T], None, None]:
        """Bracket complete caller loop bodies; close aborted ranges on scope exit."""
        with closing(self._iterate(label, values)) as steps:
            yield steps

    def _iterate[T](self, label: str, values: Iterable[T]) -> Generator[T, None, None]:
        for value in values:
            recorder = self._current
            if recorder is None:
                yield value
                continue
            index = self._calls.get(label, 0)
            self._calls[label] = index + 1
            interval = self._device_interval() if self._device_interval else None
            with recorder.span(f"{label}/{index}", device=interval):
                yield value

    def wrap[**P, R](
        self,
        label: str,
        function: Callable[P, R],
    ) -> Callable[P, R]:
        """Preserve call signature, return value and errors; index spans per request."""

        @wraps(function)
        def observed(*args: P.args, **kwargs: P.kwargs) -> R:
            recorder = self._current
            if recorder is None:
                return function(*args, **kwargs)
            index = self._calls.get(label, 0)
            self._calls[label] = index + 1
            interval = self._device_interval() if self._device_interval else None
            with recorder.span(f"{label}/{index}", device=interval):
                return function(*args, **kwargs)

        return observed
