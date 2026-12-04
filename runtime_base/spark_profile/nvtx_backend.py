"""The pip NVTX adapter, kept independent from any CUDA framework."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from nvtx import pop_range, push_range


@dataclass(frozen=True, slots=True)
class NvtxBackend:
    """Emit ranges to one NVTX domain without importing or initializing CUDA."""

    domain: str = "h3_spark"

    @contextmanager
    def annotate(self, label: str) -> Generator[None, None, None]:
        """Balance the real pip NVTX range even when the observed call fails."""
        push_range(message=label, domain=self.domain)
        try:
            yield
        finally:
            pop_range(domain=self.domain)
