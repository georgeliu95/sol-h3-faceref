"""Synchronous RDMA tensor collectives with bounded per-peer registered storage.

The caller owns a Gloo control group and calls these methods in the same order
on all its ranks. No NCCL backend or fallback is used. This initial adapter
prioritizes correctness; its CPU/GPU synchronization is visible profiling cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from threading import RLock
from typing import Literal, assert_never

import torch
import torch.distributed as dist

from .collective_agreement import make_agreement
from .collective_buffers import CollectiveConfig, PeerBuffers
from .collective_contract import Descriptor, validate_descriptors
from .collective_plan import CollectiveContractError, pair_schedule
from .collective_validation import gather_issues, overlaps, split_counts, tensor_issues

Reduction = Literal["sum", "min", "max", "unsupported"]


class RdmaCollectives:
    """Own mutable transport sequences; serialize each collective until completion."""

    def __init__(self, config: CollectiveConfig) -> None:
        self.config = config
        self.rank = dist.get_rank()
        self.index = config.global_ranks.index(self.rank)
        self.world = len(config.global_ranks)
        self.pairs = pair_schedule(config.global_ranks, config.base_port)
        self.peers = PeerBuffers(config)
        self.agreement = make_agreement(config)
        self.sequence = 0
        self.lock = RLock()
        self.closed = False

    def _agree(self, descriptor: Descriptor) -> None:
        if self.closed:
            raise CollectiveContractError("RDMA collective adapter is closed")
        local = replace(descriptor, sequence=self.sequence, ranks=self.config.global_ranks)
        validate_descriptors(self.agreement.exchange(local))
        self.sequence += 1

    def _broadcast(self, tensor: torch.Tensor, src: int) -> None:
        flat = tensor.view(-1)
        empty = flat[:0]
        for pair in self.pairs:
            if src in (pair.left, pair.right) and self.rank in (pair.left, pair.right):
                peer = pair.right if self.rank == pair.left else pair.left
                source = self.rank == src
                self.peers.channels[peer].exchange(flat if source else empty, empty if source else flat)

    def broadcast(self, tensor: torch.Tensor, src: int) -> None:
        """Mutate tensor on every non-source rank; src is a global rank."""
        with self.lock:
            count = tensor.numel()
            issues = tensor_issues([tensor])
            if src not in self.config.global_ranks:
                issues += ("broadcast source is outside the control group",)
            sends = (count,) * self.world if self.rank == src else (0,) * self.world
            receives = tuple(count if rank == src else 0 for rank in self.config.global_ranks)
            self._agree(
                Descriptor(
                    0,
                    "broadcast",
                    (),
                    str(tensor.dtype),
                    tuple(tensor.shape),
                    sends,
                    receives,
                    source=src,
                    issues=issues,
                )
            )
            self._broadcast(tensor, src)

    def _gather(self, outputs: Sequence[torch.Tensor], tensor: torch.Tensor) -> None:
        flat = tensor.view(-1)
        outputs[self.index].view(-1).copy_(flat)
        self.peers.schedule.begin(tensor)
        for pair in self.pairs:
            if self.rank in (pair.left, pair.right):
                peer = pair.right if self.rank == pair.left else pair.left
                position = self.config.global_ranks.index(peer)
                self.peers.schedule.exchange(peer, flat, outputs[position].view(-1))
        self.peers.schedule.finish(tensor)

    def all_gather(self, outputs: Sequence[torch.Tensor], tensor: torch.Tensor) -> None:
        """Write inputs to outputs in control-group rank order."""
        with self.lock:
            counts = (tensor.numel(),) * self.world
            issues = tensor_issues([tensor, *outputs]) + gather_issues(tensor, outputs, self.index)
            if len(outputs) != self.world or any(tuple(out.shape) != tuple(tensor.shape) for out in outputs):
                issues += ("gather outputs must contain one equal-shaped tensor per rank",)
            self._agree(
                Descriptor(
                    0, "gather", (), str(tensor.dtype), tuple(tensor.shape), counts, counts, issues=issues
                )
            )
            self._gather(outputs, tensor)

    def all_gather_into_tensor(self, output: torch.Tensor, tensor: torch.Tensor) -> None:
        """Write concatenated or stacked inputs into contiguous output storage."""
        with self.lock:
            counts = (tensor.numel(),) * self.world
            issues = tensor_issues([tensor, output])
            if (
                overlaps(tensor, output)
                and tensor.data_ptr()
                != output.data_ptr() + self.index * tensor.numel() * tensor.element_size()
            ):
                issues += ("gather input overlaps another rank destination",)
            if output.numel() != tensor.numel() * self.world:
                issues += ("gather output size differs from world times input size",)
            self._agree(
                Descriptor(
                    0, "gather", (), str(tensor.dtype), tuple(tensor.shape), counts, counts, issues=issues
                )
            )
            outputs = (
                list(output.view(self.world, -1).unbind(0))
                if tensor.numel()
                else [output.view(-1)] * self.world
            )
            self._gather(outputs, tensor)

    def all_to_all_single(
        self,
        output: torch.Tensor,
        tensor: torch.Tensor,
        output_split_sizes: Sequence[int] | None = None,
        input_split_sizes: Sequence[int] | None = None,
    ) -> None:
        """Mirror torch's split API; its four parameters identify distinct input/output contracts."""
        with self.lock:
            sends, send_issues = split_counts(tensor, input_split_sizes, self.world)
            receives, recv_issues = split_counts(output, output_split_sizes, self.world)
            issues = tensor_issues([tensor, output]) + send_issues + recv_issues
            if tuple(tensor.shape[1:]) != tuple(output.shape[1:]):
                issues += ("all-to-all input/output trailing dimensions differ",)
            if (
                tensor.layout == torch.strided
                and output.layout == torch.strided
                and tensor.numel()
                and tensor.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
            ):
                issues += ("in-place or overlapping all-to-all storage is unsupported",)
            self._agree(
                Descriptor(
                    0,
                    "all_to_all",
                    (),
                    str(tensor.dtype),
                    tuple(tensor.shape),
                    sends,
                    receives,
                    issues=issues,
                )
            )
            source, destination = tensor.view(-1), output.view(-1)
            own_send, own_recv = sum(sends[: self.index]), sum(receives[: self.index])
            destination[own_recv : own_recv + receives[self.index]].copy_(
                source[own_send : own_send + sends[self.index]]
            )
            self.peers.schedule.begin(tensor)
            for pair in self.pairs:
                if self.rank in (pair.left, pair.right):
                    peer = pair.right if self.rank == pair.left else pair.left
                    position = self.config.global_ranks.index(peer)
                    start_send, start_recv = sum(sends[:position]), sum(receives[:position])
                    self.peers.schedule.exchange(
                        peer,
                        source[start_send : start_send + sends[position]],
                        destination[start_recv : start_recv + receives[position]],
                    )
            self.peers.schedule.finish(tensor)

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM) -> None:
        """Reduce in deterministic group-rank order at its first rank, then broadcast."""
        with self.lock:
            supported: dict[dist.ReduceOp, Reduction] = {
                dist.ReduceOp.SUM: "sum",
                dist.ReduceOp.MIN: "min",
                dist.ReduceOp.MAX: "max",
            }
            reduction = supported.get(op, "unsupported")
            issues = tensor_issues([tensor])
            if reduction == "unsupported" or tensor.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                issues += ("only SUM/MIN/MAX on numeric non-boolean tensors are supported",)
            counts = (tensor.numel(),) * self.world
            self._agree(
                Descriptor(
                    0,
                    "reduce",
                    (),
                    str(tensor.dtype),
                    tuple(tensor.shape),
                    counts,
                    counts,
                    reduction=reduction,
                    issues=issues,
                )
            )
            root = self.config.global_ranks[0]
            flat = tensor.view(-1)
            capacity = self.config.layout.sizes[-1] // tensor.element_size()
            scratch = torch.empty(min(capacity, tensor.numel()), dtype=tensor.dtype, device=tensor.device)
            for peer in self.config.global_ranks[1:]:
                if self.rank not in (root, peer):
                    continue
                channel = self.peers.channels[peer if self.rank == root else root]
                for offset in range(0, tensor.numel(), capacity):
                    chunk = flat[offset : offset + capacity]
                    incoming = scratch[: chunk.numel()]
                    channel.exchange(
                        chunk[:0] if self.rank == root else chunk,
                        incoming if self.rank == root else incoming[:0],
                    )
                    if self.rank == root:
                        match reduction:
                            case "sum":
                                chunk.add_(incoming)
                            case "min":
                                torch.minimum(chunk, incoming, out=chunk)
                            case "max":
                                torch.maximum(chunk, incoming, out=chunk)
                            case "unsupported":
                                raise CollectiveContractError("unsupported reduction")
                            case unreachable:
                                assert_never(unreachable)
                        torch.cuda.current_stream(tensor.device).synchronize()
            self._broadcast(tensor, root)

    def close(self) -> None:
        """Close pair handles and groups; the legacy transport owns pinned allocation lifetime."""
        with self.lock:
            if not self.closed:
                self.peers.close()
                self.closed = True
