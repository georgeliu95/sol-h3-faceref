"""Fixed-capacity registered RDMA pair buffers and synchronous tensor exchange."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Protocol

import torch
import torch.distributed as dist

from .collective_agreement import agree_startup
from .collective_modes import CollectivePerformance
from .collective_plan import (
    CollectiveContractError,
    ExchangeSize,
    SlotLayout,
    chunk_rounds,
    pair_schedule,
)

if TYPE_CHECKING:
    from .spark_rdma.transport import RdmaTransport


@dataclass(frozen=True, slots=True)
class CollectiveConfig:
    control_group: dist.ProcessGroup
    global_ranks: tuple[int, ...]
    base_port: int
    layout: SlotLayout = field(default_factory=SlotLayout)
    connect_timeout_s: float = 60.0
    performance: CollectivePerformance = field(default_factory=CollectivePerformance)


class Channel(Protocol):
    def exchange(self, send: torch.Tensor, receive: torch.Tensor, *, batched: bool = False) -> None: ...
    def check_error(self) -> None: ...
    def close(self) -> None: ...


class PairChannel:
    """Own reusable slots; all copies finish before a slot can be reused."""

    def __init__(self, transport: RdmaTransport, layout: SlotLayout) -> None:
        self.transport = transport
        self.layout = layout
        self.send = [transport.view("send", off, (size,), torch.uint8) for off, _, size in layout.slots]
        self.receive = [transport.view("recv", off, (size,), torch.uint8) for off, _, size in layout.slots]

    def exchange(self, send: torch.Tensor, receive: torch.Tensor, *, batched: bool = False) -> None:
        """Schedule matched chunks; batched callers must synchronize and check_error once."""
        size = ExchangeSize(send.numel(), receive.numel(), send.element_size())
        stream = torch.cuda.current_stream(send.device)
        for part in chunk_rounds(size, self.layout.sizes):
            outgoing, incoming = self.send[part.slot], self.receive[part.slot]
            send_bytes, recv_bytes = part.send * size.element_bytes, part.receive * size.element_bytes
            if send_bytes != outgoing.numel():
                outgoing.zero_()
            if send_bytes:
                outgoing[:send_bytes].copy_(send[part.offset : part.offset + part.send].view(torch.uint8))
            self.transport.post(part.slot, stream)
            self.transport.wait(part.slot, stream)
            if recv_bytes:
                receive[part.offset : part.offset + part.receive].copy_(
                    incoming[:recv_bytes].view(receive.dtype)
                )
            # wait(N) -> consume recv(N) -> produce send(N+1) -> post(N+1).
            # C progress requires peer READY(N+1) before overwriting its recv slot;
            # that READY is only issued after this stream consumed recv(N).
            if not batched:
                stream.synchronize()
                self.check_error()

    def check_error(self) -> None:
        """Check native completion status after the caller's final stream synchronization."""
        if self.transport.error():
            raise CollectiveContractError("RDMA transfer failed; no fallback is permitted")

    def close(self) -> None:
        self.transport.close()


class PeerSchedule:
    """Cache peer streams and serialize rounds; the caller joins before returning storage."""

    def __init__(self, channels: Mapping[int, Channel], performance: CollectivePerformance) -> None:
        self.channels = channels
        self.performance = performance
        self.streams: dict[int, torch.cuda.Stream] = {}
        self.used: list[int] = []
        self.producer = torch.cuda.Event() if performance.parallel_peers else None

    def begin(self, tensor: torch.Tensor) -> None:
        """Publish caller work, including its own-slice copy, before peer readers run."""
        self.used.clear()
        if self.producer is not None:
            self.producer.record(torch.cuda.current_stream(tensor.device))

    def exchange(self, peer: int, send: torch.Tensor, receive: torch.Tensor) -> None:
        """Each peer keeps its READY/wait/consume sequence on a single stream."""
        if self.producer is None:
            self.channels[peer].exchange(send, receive, batched=self.performance.batched)
            return
        stream = self.streams.get(peer)
        if stream is None or stream.device != send.device:
            stream = torch.cuda.Stream(device=send.device)
            self.streams[peer] = stream
        stream.wait_event(self.producer)
        with torch.cuda.stream(stream):
            self.channels[peer].exchange(send, receive, batched=True)
            send.record_stream(stream)
            receive.record_stream(stream)
        self.used.append(peer)

    def finish(self, tensor: torch.Tensor) -> None:
        """Join all independent peers before a single synchronization and error checks."""
        caller = torch.cuda.current_stream(tensor.device)
        if self.producer is not None:
            for peer in self.used:
                caller.wait_stream(self.streams[peer])
        caller.synchronize()
        if self.performance.batched:
            for channel in self.channels.values():
                channel.check_error()


class PeerBuffers:
    """Own fixed-size peer transports; every WORLD rank participates in group setup."""

    def __init__(self, config: CollectiveConfig) -> None:
        if dist.get_backend(config.control_group) != "gloo":
            raise CollectiveContractError("RDMA collective control group must use Gloo")
        actual = tuple(dist.get_process_group_ranks(config.control_group))
        if actual != config.global_ranks:
            raise CollectiveContractError("configured rank order differs from the control group")
        if actual != tuple(range(dist.get_world_size())):
            raise CollectiveContractError(
                "RDMA pair setup requires every default WORLD rank; proper subgroups are unsupported"
            )
        agree_startup(config)
        from .spark_rdma.transport import RdmaTransport

        self.channels: dict[int, Channel] = {}
        self.groups: list[dist.ProcessGroup] = []
        self.rank = dist.get_rank()
        self.layout = config.layout
        # All WORLD ranks must advance PyTorch group bookkeeping in the same order.
        # Only pair endpoints own the returned group and its RDMA transport.
        for pair in pair_schedule(actual, config.base_port):
            failure = ""
            try:
                group = dist.new_group(
                    ranks=[pair.left, pair.right],
                    backend="gloo",
                    timeout=timedelta(seconds=config.connect_timeout_s),
                    use_local_synchronization=False,
                )
                if self.rank in (pair.left, pair.right):
                    self.groups.append(group)
                    transport = RdmaTransport(
                        group,
                        config.layout.bytes_per_buffer,
                        list(config.layout.slots),
                        port=pair.port,
                        connect_timeout_s=config.connect_timeout_s,
                    )
                    peer = pair.right if self.rank == pair.left else pair.left
                    self.channels[peer] = PairChannel(transport, config.layout)
            except (RuntimeError, OSError) as exc:
                failure = str(exc)
            failures: list[str | None] = [None] * len(actual)
            dist.all_gather_object(failures, failure, group=config.control_group)
            if any(failures):
                self.close()
                raise CollectiveContractError(f"RDMA pair setup failed: {failures}")
        self.schedule = PeerSchedule(self.channels, config.performance)

    def close(self) -> None:
        for channel in self.channels.values():
            channel.close()
        self.channels.clear()
        for group in self.groups:
            dist.destroy_process_group(group)
        self.groups.clear()
