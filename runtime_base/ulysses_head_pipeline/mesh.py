"""Fail-closed two/four/eight-rank mesh of independent two-peer RDMA engines."""
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
import os

import torch
import torch.distributed as dist

from .mesh_buffers import MeshContractError, SlotLayout, pair_port, pairs, valid_tokens
from .mesh_views import PeerMesh, PeerViews, Transport
from .pipeline import Attention, HeadGroupPipeline as LegacyPipeline, _Buffers

ShapeKey = tuple[int, tuple[int, ...], int, int, int, torch.dtype, torch.device]
LayoutSignature = tuple[int, tuple[int, ...], int, int, int, str, int, int, int]


@dataclass(frozen=True, slots=True)
class RdmaFactory:
    """Port-aware transport configuration; no transport resources until first shape."""
    qps: int = 4
    chunk: int = 1 << 20
    port: int = 20411
    connect_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not 1 <= self.qps <= 8 or self.chunk <= 0 or self.connect_timeout_s <= 0:
            raise MeshContractError("invalid RDMA QP, chunk, or connection timeout")

    def __call__(self, group: dist.ProcessGroup, nbytes: int,
                 slots: list[tuple[int, int, int]]) -> Transport:
        return self.create(group, nbytes, slots, self.port)

    def create(self, group: dist.ProcessGroup, nbytes: int,
               slots: list[tuple[int, int, int]], port: int) -> Transport:
        raise NotImplementedError("spark_rdma transport is not included in this single-node release; use NCCL")


def rdma_factory(*, qps: int = 4, chunk: int = 1 << 20, port: int = 20411,
                 connect_timeout_s: float = 60.0) -> RdmaFactory:
    """Factory compatible with both H3 and LTX's pipeline configuration seam."""
    raise ValueError("spark_rdma transport is not included in this single-node release; use NCCL")


class HeadGroupPipeline(LegacyPipeline):
    """Mutate only one shape's buffers; RDMA errors never select a fallback path."""

    def __init__(self, group: dist.ProcessGroup | None, schedule: int | Sequence[int],
                 transport: RdmaFactory | str | None = None, *, priority: int = 0,
                 name: str = "ulysses_head_pipeline") -> None:
        requested = transport == "rdma" or isinstance(transport, RdmaFactory)
        if os.environ.get("SPARK_RDMA_STRICT") == "1" and not requested:
            raise MeshContractError("strict RDMA requires the mesh rdma_factory or 'rdma'")
        self.rdma = transport if isinstance(transport, RdmaFactory) else RdmaFactory()
        self.mesh_enabled = requested
        self.mesh_closed = False
        self.mesh_failed = False
        super().__init__(group, schedule, None if requested else transport, priority=priority, name=name)
        if requested:
            pairs(self.world)

    def describe(self) -> str:
        if self.mesh_enabled:
            return f"rdma-mesh-{self.world}" if self.transport is not None else "rdma-mesh-uninitialized"
        return super().describe()

    def close(self) -> None:
        self.mesh_closed = True
        super().close()

    def run(self, xs: Sequence[torch.Tensor], attention: Attention,
            length: int | None = None) -> torch.Tensor:
        if self.mesh_enabled:
            if self.mesh_closed or self.mesh_failed:
                raise MeshContractError("RDMA mesh is closed or failed")
            if not xs:
                raise MeshContractError("RDMA attention needs at least one input")
            t, heads, d = xs[0].shape[-3:]
            key = (len(xs), self.sizes(heads), self.world, t, d, xs[0].dtype, xs[0].device)
            if self.transport_key is not None and self.transport_key != key:
                raise MeshContractError("bounded RDMA mesh rejects shape changes")
        return super().run(xs, attention, length)

    def _transport(self, key: ShapeKey) -> PeerMesh | None:
        if not self.mesh_enabled:
            return super()._transport(key)
        if self.transport is not None:
            return self.transport
        n, sizes, _, t, d, dtype, _ = key
        layout = SlotLayout.create(n, sizes, t, d, torch.empty((), dtype=dtype).element_size())
        pinned = (self.world - 1) * (2 * layout.nbytes + 8 * len(layout.slots))
        limit = int(os.environ.get("SPARK_RDMA_MAX_PINNED_BYTES", str(4 << 30)))
        if pinned > limit:
            raise MeshContractError(f"RDMA pinned bytes {pinned} exceed cap {limit}")
        global_ranks = [dist.get_global_rank(self.group, r) for r in range(self.world)]
        topology = pairs(self.world)
        # Every global rank calls these constructors in the same order; no CUDA collective.
        timeout = timedelta(seconds=self.rdma.connect_timeout_s + 30)
        control = dist.new_group(ranks=global_ranks, backend="gloo", timeout=timeout)
        signature: LayoutSignature = (n, sizes, self.world, t, d, str(dtype), self.rdma.port,
                                      self.rdma.qps, self.rdma.chunk)
        signatures: list[LayoutSignature | None] = [None] * self.world
        dist.all_gather_object(signatures, signature, group=control)
        if any(value != signature for value in signatures):
            self.mesh_failed = True
            raise MeshContractError(f"RDMA mesh layout/config differs across ranks: {signatures}")
        pair_groups = [dist.new_group(ranks=[global_ranks[a], global_ranks[b]], backend="gloo", timeout=timeout)
                       for a, b in topology]
        transports: dict[int, Transport] = {}
        self.mesh_failed = True
        for (a, b), pair_group in zip(topology, pair_groups):
            error: str | None = None
            if self.rank in (a, b):
                peer = b if self.rank == a else a
                try:
                    transports[peer] = self.rdma.create(pair_group, layout.nbytes, list(layout.slots),
                                                       pair_port(self.rdma.port, self.world, a, b))
                except (RuntimeError, OSError, ValueError) as exc:
                    error = f"pair {(a, b)}: {exc}"
            errors: list[str | None] = [None] * self.world
            dist.all_gather_object(errors, error, group=control)
            if any(errors):
                for rx in transports.values():
                    rx.close()
                raise MeshContractError(f"RDMA initialization failed: {errors}")
        views = {p: PeerViews.create(rx, layout, n, sizes, t, d, dtype) for p, rx in transports.items()}
        self.transport = PeerMesh(transports, views)
        self.transport_key = key
        self.mesh_failed = False
        print(f"[{self.name}] rank {self.rank}: rdma-mesh-{self.world}, peers={tuple(transports)}, "
              f"pinned_bytes={pinned}, slots={len(layout.slots)}", flush=True)
        return self.transport

    def _run_transport(self, rx: PeerMesh, xs: Sequence[torch.Tensor], attention: Attention,
                       length: int, sizes: tuple[int, ...], buf: _Buffers) -> None:
        groups, n, rank = len(sizes), len(xs), self.rank
        t, d = xs[0].shape[0], xs[0].shape[2]
        caller, comm = torch.cuda.current_stream(), self.stream
        if rx.error():
            raise MeshContractError("RDMA mesh progress failed")
        self._pack(xs, sizes, buf,
                   lambda i: [(p, views.send_all[i]) for p, views in rx.views.items()],
                   lambda g, i: [(p, views.send_inputs[g][i]) for p, views in rx.views.items()])
        for transport in rx.transports.values():
            for g in range(groups):
                transport.post(g, caller)
        ready = [torch.cuda.Event() for _ in sizes]
        comm.wait_stream(caller)
        with torch.cuda.stream(comm):
            for g in range(groups):
                for peer, transport in rx.transports.items():
                    transport.wait(g, comm)
                    for i, src in enumerate(rx.views[peer].recv_inputs[g]):
                        buf.inputs[g][i, peer].copy_(src)
                ready[g].record(comm)
        keep: list[torch.Tensor] = []
        own_valid = valid_tokens(length, t, rank)
        for g, c in enumerate(sizes):
            caller.wait_event(ready[g])
            out = attention(buf.inputs[g].view(n, self.world * t, c, d)[:, :length], g)
            out = out.reshape(out.shape[-3:])
            keep.append(out)
            buf.outputs[g][rank, :own_valid].copy_(out[rank * t:rank * t + own_valid])
            buf.outputs[g][rank, own_valid:].zero_()
            done = torch.cuda.Event()
            done.record(caller)
            with torch.cuda.stream(comm):
                comm.wait_event(done)
                for peer, transport in rx.transports.items():
                    valid = valid_tokens(length, t, peer)
                    send = rx.views[peer].send_outputs[g]
                    send[:valid].copy_(out[peer * t:peer * t + valid])
                    send[valid:].zero_()
                    transport.post(groups + g, comm)
                for peer, transport in rx.transports.items():
                    transport.wait(groups + g, comm)
                    buf.outputs[g][peer].copy_(rx.views[peer].recv_outputs[g])
        caller.wait_stream(comm)
        for out in keep:
            out.record_stream(comm)
        if rx.error():
            raise MeshContractError("RDMA mesh progress failed")
