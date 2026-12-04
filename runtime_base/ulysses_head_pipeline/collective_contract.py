"""Collectively reject mismatched calls before any RDMA payload is posted."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .collective_plan import CollectiveContractError

Operation = Literal["broadcast", "gather", "all_to_all", "reduce"]


@dataclass(frozen=True, slots=True)
class Descriptor:
    sequence: int
    operation: Operation
    ranks: tuple[int, ...]
    dtype: str
    shape: tuple[int, ...]
    sends: tuple[int, ...]
    receives: tuple[int, ...]
    source: int = -1
    reduction: str = ""
    issues: tuple[str, ...] = ()


def validate_descriptors(values: list[Descriptor]) -> None:
    """Validate operation ordering, layouts and directed peer byte counts."""
    if not values:
        raise CollectiveContractError("collective has no descriptors")
    first = values[0]
    signature = (first.sequence, first.operation, first.ranks, first.dtype, first.source, first.reduction)
    if len(values) != len(first.ranks):
        raise CollectiveContractError("control group size differs from configured rank set")
    for index, item in enumerate(values):
        if item.issues:
            raise CollectiveContractError(f"rank {first.ranks[index]} rejected collective: {item.issues}")
        if (item.sequence, item.operation, item.ranks, item.dtype, item.source, item.reduction) != signature:
            raise CollectiveContractError("collective sequence, operation, ranks, dtype or source mismatch")
        if first.operation != "all_to_all" and item.shape != first.shape:
            raise CollectiveContractError("collective requires the same input shape on every rank")
        if len(item.sends) != len(values) or len(item.receives) != len(values):
            raise CollectiveContractError("per-peer counts do not match world size")
        if min(item.sends + item.receives) < 0:
            raise CollectiveContractError("negative collective element count")
    for source, item in enumerate(values):
        for destination, count in enumerate(item.sends):
            if count != values[destination].receives[source]:
                raise CollectiveContractError(f"count mismatch on directed edge {source}->{destination}")
