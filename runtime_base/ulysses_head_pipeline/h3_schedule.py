"""Balanced per-rank head groups for the opt-in H3 uneven pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class H3ScheduleError(ValueError):
    local_heads: int
    groups: int

    def __str__(self) -> str:
        return f"H3 groups must satisfy 1 <= groups <= local heads, got {self.groups}/{self.local_heads}"


def balanced_head_schedule(local_heads: int, groups: int) -> tuple[int, ...]:
    """Split every local head once; assign remainder heads to the earliest groups."""
    if local_heads <= 0 or groups <= 0 or groups > local_heads:
        raise H3ScheduleError(local_heads, groups)
    width, remainder = divmod(local_heads, groups)
    return tuple(width + (index < remainder) for index in range(groups))
