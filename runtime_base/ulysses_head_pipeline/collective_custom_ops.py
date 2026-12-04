"""Opaque RDMA mutators for torch.compile fullgraph capture.

Schemas declare caller-owned destination mutations and return no aliases. Fake
kernels access no transport or data, and allocate no tensors. Runtime kernels
resolve the exact process-group name before checking the WORLD-only contract.
The c10d resolver and traceable group_name property are verified against 2.14.1.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .collective_plan import CollectiveContractError


def _group(name: str) -> dist.ProcessGroup:
    from torch.distributed.distributed_c10d import _resolve_process_group

    from .collective_ops import _checked_group

    return _checked_group(_resolve_process_group(name))


@torch.library.custom_op("spark_rdma_collectives::broadcast_", mutates_args={"tensor"}, device_types="cuda")
def broadcast_(tensor: torch.Tensor, src: int, group_name: str) -> None:
    """Broadcast into the existing tensor without exposing transport internals to Dynamo."""
    from .collective_ops import _adapter

    group = _group(group_name)
    if dist.get_world_size(group) > 1:
        _adapter(group).broadcast(tensor, src)
    elif src != 0:
        raise CollectiveContractError("singleton WORLD broadcast source must be zero")


@broadcast_.register_fake
def _broadcast_fake(tensor: torch.Tensor, src: int, group_name: str) -> None:
    """Broadcast changes tensor values only; schema records the mutation."""


@torch.library.custom_op(
    "spark_rdma_collectives::all_gather_into_tensor_", mutates_args={"output"}, device_types="cuda"
)
def all_gather_into_tensor_(output: torch.Tensor, tensor: torch.Tensor, group_name: str) -> None:
    """Gather into caller-owned output storage."""
    from .collective_ops import _adapter

    group = _group(group_name)
    if dist.get_world_size(group) == 1:
        output.copy_(tensor)
    else:
        _adapter(group).all_gather_into_tensor(output, tensor)


@all_gather_into_tensor_.register_fake
def _gather_into_fake(output: torch.Tensor, tensor: torch.Tensor, group_name: str) -> None:
    """Output metadata and storage identity are unchanged."""


@torch.library.custom_op("spark_rdma_collectives::all_gather_", mutates_args={"outputs"}, device_types="cuda")
def all_gather_(outputs: list[torch.Tensor], tensor: torch.Tensor, group_name: str) -> None:
    """Declare every output-list tensor mutable while preserving the input."""
    from .collective_ops import _adapter

    group = _group(group_name)
    if dist.get_world_size(group) == 1:
        outputs[0].copy_(tensor)
    else:
        _adapter(group).all_gather(outputs, tensor)


@all_gather_.register_fake
def _gather_fake(outputs: list[torch.Tensor], tensor: torch.Tensor, group_name: str) -> None:
    """List elements keep their metadata; no new tensors or aliases are returned."""


@torch.library.custom_op(
    "spark_rdma_collectives::all_to_all_single_", mutates_args={"output"}, device_types="cuda"
)
def all_to_all_single_(
    output: torch.Tensor,
    tensor: torch.Tensor,
    output_splits: list[int] | None,
    input_splits: list[int] | None,
    group_name: str,
) -> None:
    """Preserve both split lists and the destination mutation across the opaque call."""
    from .collective_ops import _adapter

    group = _group(group_name)
    if dist.get_world_size(group) == 1:
        output.copy_(tensor)
    else:
        _adapter(group).all_to_all_single(output, tensor, output_splits, input_splits)


@all_to_all_single_.register_fake
def _all_to_all_fake(
    output: torch.Tensor,
    tensor: torch.Tensor,
    output_splits: list[int] | None,
    input_splits: list[int] | None,
    group_name: str,
) -> None:
    """The explicit output tensor already carries its result shape and dtype."""


@torch.library.custom_op("spark_rdma_collectives::all_reduce_", mutates_args={"tensor"}, device_types="cuda")
def all_reduce_(tensor: torch.Tensor, reduction: str, group_name: str) -> None:
    """Decode supported reductions inside the runtime kernel, outside graph tracing."""
    from .collective_ops import _adapter

    group = _group(group_name)
    operations = {"sum": dist.ReduceOp.SUM, "min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX}
    if dist.get_world_size(group) > 1:
        # An unsupported op still reaches the adapter's collective agreement gate.
        _adapter(group).all_reduce(tensor, operations.get(reduction, dist.ReduceOp.PRODUCT))
    elif reduction not in operations:
        raise CollectiveContractError("only SUM/MIN/MAX reductions are supported")


@all_reduce_.register_fake
def _reduce_fake(tensor: torch.Tensor, reduction: str, group_name: str) -> None:
    """Reduction changes values only; shape, dtype, device and storage stay fixed."""
