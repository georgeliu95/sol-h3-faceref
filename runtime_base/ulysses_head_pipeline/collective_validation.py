"""Local tensor and split contracts, returned as issues for collective agreement."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

import torch


def tensor_issues(values: Sequence[torch.Tensor]) -> tuple[str, ...]:
    """Report unsupported inputs without letting one rank leave before agreement."""
    issues: list[str] = []
    for tensor in values:
        if tensor.device.type != "cuda" or tensor.layout != torch.strided or not tensor.is_contiguous():
            issues.append("only contiguous strided CUDA tensors are supported")
        if tensor.element_size() not in (1, 2, 4, 8) or tensor.is_complex() or tensor.is_quantized:
            issues.append("unsupported tensor element type")
    if values and any(t.dtype != values[0].dtype or t.device != values[0].device for t in values):
        issues.append("local collective tensors must share dtype and device")
    return tuple(issues)


def split_counts(
    tensor: torch.Tensor, splits: Sequence[int] | None, world: int
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Translate PyTorch dimension-zero split sizes into flat element counts."""
    if tensor.ndim == 0:
        return (0,) * world, ("all-to-all requires a dimension-zero extent",)
    if splits is None:
        if tensor.shape[0] % world:
            return (0,) * world, ("equal all-to-all splits must divide dimension zero",)
        sizes = (tensor.shape[0] // world,) * world
    else:
        sizes = tuple(splits)
    if len(sizes) != world or any(size < 0 for size in sizes) or sum(sizes) != tensor.shape[0]:
        return (0,) * world, ("split sizes must cover dimension zero once",)
    return tuple(size * prod(tensor.shape[1:]) for size in sizes), ()


def overlaps(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Compare contiguous byte ranges without allocating a storage-sized view."""
    if (
        first.layout != torch.strided
        or second.layout != torch.strided
        or not first.numel()
        or not second.numel()
    ):
        return False
    return (
        first.data_ptr() < second.data_ptr() + second.numel() * second.element_size()
        and second.data_ptr() < first.data_ptr() + first.numel() * first.element_size()
    )


def gather_issues(tensor: torch.Tensor, outputs: Sequence[torch.Tensor], index: int) -> tuple[str, ...]:
    """Only the rank's own complete output view may alias its input."""
    for position, output in enumerate(outputs):
        if overlaps(tensor, output) and (position != index or tensor.data_ptr() != output.data_ptr()):
            return ("gather input overlaps a destination that would corrupt pending sends",)
        if any(overlaps(output, other) for other in outputs[:position]):
            return ("gather output destinations overlap",)
    return ()
