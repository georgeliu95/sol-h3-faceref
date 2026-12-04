"""Head-group pipelined Ulysses attention: one head group's attention overlaps the other groups' exchanges.

One attention call of a sequence-parallel (Ulysses) model: each rank holds ``n`` inputs ``[t, H, d]`` for its ``t``
tokens and all ``H`` heads (q, k, v and any other per-head input, e.g. VSA-H3's compression gate); rank ``r`` computes
heads ``r*h .. r*h+h-1`` (``h = H / world``) over all ``world*t`` tokens, or over the first ``length`` of them when the
rest is padding; the result is ``[t, H, d]`` again. The schedule splits each rank's ``h`` heads into groups (``G``
equal groups, or explicit sizes); group ``i`` takes heads ``off_i .. off_i+c_i-1`` of every destination rank.

Schedule (the LTX v4 schedule of Sol-H3-Spark): the caller stream packs every group once -- the peers' shares into the
send buffers, its own share straight into the group's device buffer; all groups' input exchanges are queued at once on
the exchange stream; the caller stream runs group ``i``'s attention as soon as it arrived, and each group's output goes
back to its token owners as soon as its attention is done. Transports:

- NCCL (default): ``batch_isend_irecv`` per group on ``group``, issued from the exchange stream.
- a transport factory ``(group, nbytes, slots) -> transport`` (2 ranks), with ``slots = [(send_offset, recv_offset,
  bytes)]`` into one send and one receive buffer and the transport offering ``view(which, offset, shape, dtype)``,
  ``post(slot, stream)``, ``wait(slot, stream)``, ``error()`` and ``close()``. ``"rdma"`` selects
  :mod:`ulysses_head_pipeline.spark_rdma`: RDMA from host-pinned buffers, for DGX Spark (GB10), which has no GPUDirect
  RDMA -- there NCCL stages every chunk through host memory with a 4-CTA kernel, which waits for SMs behind a long
  attention or GEMM grid; with this transport only stream memory operations and copy-engine copies run beside the
  attention. Created at the first call of a shape (collective); if creating it fails on any rank, every rank uses
  NCCL. One transport per pipeline: other shapes use NCCL.

Exactness: the result equals the unpipelined exchange bit for bit when the attention's bits per head do not depend on
how many heads one call gets. Plain attention kernels are per head; VSA-H3 on GB10 is not as is (its FP32 pooled-tile
matmuls get other cuBLAS kernels below 14 heads per call) -- see docs/RESULTS_CN.md.

Use one instance serially on one caller stream: buffers persist per shape and each call ends with the caller stream
waiting for the exchange stream, so the next call's pack cannot overwrite a buffer still in flight. No autograd, no
CUDA graph capture. ``run`` returns a fresh tensor shaped like its first input.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist

# attention(x, i): x = group i's n inputs over the gathered tokens, [n, S, c, d] (a view, S = length);
# returns [S, c, d] (leading size-1 dimensions allowed).
Attention = Callable[[torch.Tensor, int], torch.Tensor]


class _Buffers:
    """Device buffers of one shape: per group, the n inputs from every rank [n, world, t, c, d] and the outputs for
    this rank's tokens from every rank's heads [world, t, c, d]. Equal groups share one tensor each (one pack copy
    and one result copy per input instead of one per group)."""

    def __init__(self, n: int, sizes: tuple[int, ...], world: int, t: int, d: int, dtype: torch.dtype,
                 device: torch.device) -> None:
        self.uniform = len(set(sizes)) == 1
        self.inputs_all = self.outputs_all = None
        if self.uniform:
            self.inputs_all = torch.empty((len(sizes), n, world, t, sizes[0], d), dtype=dtype, device=device)
            self.outputs_all = torch.empty((len(sizes), world, t, sizes[0], d), dtype=dtype, device=device)
            self.inputs, self.outputs = list(self.inputs_all.unbind(0)), list(self.outputs_all.unbind(0))
        else:
            self.inputs = [torch.empty((n, world, t, c, d), dtype=dtype, device=device) for c in sizes]
            self.outputs = [torch.empty((world, t, c, d), dtype=dtype, device=device) for c in sizes]
        self.sends: list[torch.Tensor] | None = None  # NCCL send buffers, made on first use
        self.sends_all: torch.Tensor | None = None
        self.peer_inputs: list[list[torch.Tensor]] | None = None  # transport: inputs[g][i, peer] views, made once


class HeadGroupPipeline:
    """``schedule``: ``G`` equal groups per rank, or the group sizes (summing to ``H / world``). ``transport``: None
    or ``"nccl"``, ``"rdma"``, or a transport factory (see the module docstring). ``name`` prefixes the log lines."""

    def __init__(self, group: dist.ProcessGroup | None, schedule: int | Sequence[int], transport: Any = None, *,
                 priority: int = 0, name: str = "ulysses_head_pipeline") -> None:
        self.group = group if group is not None else dist.group.WORLD
        self.world, self.rank = dist.get_world_size(self.group), dist.get_rank(self.group)
        self.schedule = schedule if isinstance(schedule, int) else tuple(schedule)
        if transport == "rdma":
            raise ValueError("transport='rdma' (spark_rdma) is not supported in this single-node release; use 'nccl'")
        self.transport_factory = None if transport in (None, "nccl") else transport
        self.transport: Any = None
        self.transport_key: tuple | None = None
        self.stream = torch.cuda.Stream(priority=priority)
        self.name = name
        self._buffers: dict[tuple, _Buffers] = {}

    def describe(self) -> str:
        return type(self.transport).__name__ if self.transport is not None else "nccl"

    def close(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def sizes(self, heads: int) -> tuple[int, ...]:
        if heads % self.world:
            raise ValueError(f"{heads} heads do not divide over {self.world} ranks")
        h = heads // self.world
        if isinstance(self.schedule, int):
            if self.schedule <= 0 or h % self.schedule:
                raise ValueError(f"{h} heads per rank do not split into {self.schedule} equal groups")
            return (h // self.schedule, ) * self.schedule
        if min(self.schedule) <= 0 or sum(self.schedule) != h:
            raise ValueError(f"schedule {self.schedule} must be positive and sum to {h}")
        return self.schedule

    def run(self, xs: Sequence[torch.Tensor], attention: Attention, length: int | None = None) -> torch.Tensor:
        """xs: n tensors [t, H, d] (leading size-1 dimensions allowed, e.g. [1, t, H, d]), this rank's tokens and
        every head. Returns a fresh tensor shaped like xs[0]; token rows past ``length`` (padding) are zero."""
        shape = xs[0].shape
        xs = [x.reshape(x.shape[-3:]) for x in xs]
        t, heads, d = xs[0].shape
        if any(x.shape != xs[0].shape or x.dtype != xs[0].dtype for x in xs):
            raise ValueError("the inputs must share shape and dtype")
        length = self.world * t if length is None else length
        if not 0 < length <= self.world * t:
            raise ValueError(f"length {length} outside 1..{self.world * t}")
        sizes = self.sizes(heads)
        key = (len(xs), sizes, self.world, t, d, xs[0].dtype, xs[0].device)
        buf = self._buffers.get(key)
        if buf is None:
            buf = self._buffers[key] = _Buffers(len(xs), sizes, self.world, t, d, xs[0].dtype, xs[0].device)
        rx = self._transport(key)
        if rx is not None:
            self._run_transport(rx, xs, attention, length, sizes, buf)
        else:
            self._run_nccl(xs, attention, length, sizes, buf)
        # outputs[g][r]: heads r*h + off_g .. of my tokens -> [t, H, d]
        result = torch.empty(shape, dtype=xs[0].dtype, device=xs[0].device)
        rows = result.view(t, heads, d).unflatten(1, (self.world, heads // self.world))
        if buf.uniform:
            rows.unflatten(2, (len(sizes), sizes[0])).copy_(buf.outputs_all.permute(2, 1, 0, 3, 4))
        else:
            off = 0
            for c, out in zip(sizes, buf.outputs):
                rows[:, :, off:off + c].copy_(out.permute(1, 0, 2, 3))
                off += c
        return result

    def _transport(self, key: tuple):
        """The transport for this shape, created on the first call with it (collective on every rank)."""
        if self.transport_factory is None or self.world != 2:
            return None
        if self.transport_key is None:
            self.transport_key = key
            n, sizes, _, t, d, dtype, _ = key
            esize = torch.empty((), dtype=dtype).element_size()
            bi, bo = [n * t * c * d * esize for c in sizes], [t * c * d * esize for c in sizes]
            offsets = [sum(bi[:g]) for g in range(len(sizes))] + [sum(bi) + sum(bo[:g]) for g in range(len(sizes))]
            slots = [(o, o, b) for o, b in zip(offsets, bi + bo)]
            nbytes = sum(bi) + sum(bo)
            transport, error = None, None
            try:
                transport = self.transport_factory(self.group, nbytes, slots)
            except Exception as exc:  # noqa: BLE001 -- any failure means NCCL on every rank
                error = exc
            ok = torch.tensor([0 if transport is None else 1], dtype=torch.int32, device="cuda")
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
            if int(ok.item()) == 1:
                # rows past ``length`` of an output slot are never written by the copies: send zeros there
                transport.view("send", 0, (nbytes, ), torch.uint8).zero_()
                self.transport, self.slot_offsets = transport, offsets
                self.slot_views = self._slot_views(key)
                print(f"[{self.name}] rank {self.rank}: {type(transport).__name__}, {len(slots)} slots, "
                      f"{nbytes / 2**20:.1f} MiB each way, shape {key[:-1]}", flush=True)
            else:
                if transport is not None:
                    transport.close()
                print(f"[{self.name}] rank {self.rank}: transport unavailable ({error or 'failed on a peer'}), "
                      f"NCCL instead", flush=True)
        return self.transport if self.transport_key == key else None

    def _slot_views(self, key: tuple) -> dict:
        """Tensor views of the transport's slots, made once: a layer calls run about once per millisecond, and per-call
        view construction (G * (2n + 2) of them) is CPU time the caller stream may wait for."""
        n, sizes, _, t, d, dtype, _ = key
        rx, offs, groups = self.transport, self.slot_offsets, len(sizes)
        send_in = [rx.view("send", offs[g], (n, t, c, d), dtype) for g, c in enumerate(sizes)]
        recv_in = [rx.view("recv", offs[g], (n, t, c, d), dtype) for g, c in enumerate(sizes)]
        send_all = rx.view("send", 0, (groups, n, t, sizes[0], d), dtype) if len(set(sizes)) == 1 else None
        return {"send_in": [list(x.unbind(0)) for x in send_in],  # [g][i]: [t, c, d]
                "recv_in": [list(x.unbind(0)) for x in recv_in],
                "send_out": [rx.view("send", offs[groups + g], (t, c, d), dtype) for g, c in enumerate(sizes)],
                "recv_out": [rx.view("recv", offs[groups + g], (t, c, d), dtype) for g, c in enumerate(sizes)],
                "send_all": None if send_all is None else list(send_all.unbind(1))}  # [i]: [G, t, c, d]

    def _pack(self, xs, sizes, buf: _Buffers, peer_dst_all, peer_dst) -> None:
        """Every group's share of every input: mine into buf.inputs[g][i, rank], rank r's into the send buffer that
        peer_dst_all(i) (equal groups: [(r, [G, t, c, d])]) or peer_dst(g, i) ([(r, [t, c, d])]) names."""
        world, rank = self.world, self.rank
        if buf.uniform:
            for i, x in enumerate(xs):
                src = x.unflatten(1, (world, len(sizes), sizes[0])).permute(2, 1, 0, 3, 4)  # [G, world, t, c, d]
                buf.inputs_all[:, i, rank].copy_(src[:, rank])
                for r, dst in peer_dst_all(i):
                    dst.copy_(src[:, r])
            return
        off = 0
        for g, c in enumerate(sizes):
            for i, x in enumerate(xs):
                src = x.unflatten(1, (world, -1))[:, :, off:off + c].permute(1, 0, 2, 3)  # [world, t, c, d]
                buf.inputs[g][i, rank].copy_(src[rank])
                for r, dst in peer_dst(g, i):
                    dst.copy_(src[r])
            off += c

    def _run_transport(self, rx, xs, attention: Attention, length: int, sizes, buf: _Buffers) -> None:
        """Pack into the transport's send buffer and post every group's input slot at once on the caller stream; per
        group the exchange stream waits for its slot and copies it into device memory (the GPU does not hold
        host-pinned memory in L2, so the attention reads a device copy) while the caller stream runs the previous
        group's attention; each group's output goes back through its own slot."""
        n, groups, world, rank, peer, comm = len(xs), len(sizes), self.world, self.rank, 1 - self.rank, self.stream
        t, d = xs[0].shape[0], xs[0].shape[2]
        caller = torch.cuda.current_stream()
        views = self.slot_views
        send_out, recv_out = views["send_out"], views["recv_out"]
        if buf.uniform:
            self._pack(xs, sizes, buf, lambda i: [(peer, views["send_all"][i])], None)
        else:
            self._pack(xs, sizes, buf, None, lambda g, i: [(peer, views["send_in"][g][i])])
        if buf.peer_inputs is None:
            buf.peer_inputs = [list(x[:, peer].unbind(0)) for x in buf.inputs]
        for g in range(groups):
            rx.post(g, caller)
        ready = [torch.cuda.Event() for _ in range(groups)]
        comm.wait_stream(caller)
        with torch.cuda.stream(comm):
            for g in range(groups):
                rx.wait(g, comm)
                for dst, src in zip(buf.peer_inputs[g], views["recv_in"][g]):
                    dst.copy_(src)  # host-pinned -> device: copy engine
                ready[g].record(comm)
        own_valid = max(0, min(length, (rank + 1) * t) - rank * t)
        peer_valid = max(0, min(length, (peer + 1) * t) - peer * t)
        keep = []
        for g, c in enumerate(sizes):
            caller.wait_event(ready[g])
            out = attention(buf.inputs[g].view(n, world * t, c, d)[:, :length], g)
            out = out.reshape(out.shape[-3:])
            keep.append(out)
            buf.outputs[g][rank, :own_valid].copy_(out[rank * t:rank * t + own_valid])
            if own_valid < t:
                buf.outputs[g][rank, own_valid:].zero_()
            done = torch.cuda.Event()
            done.record(caller)
            with torch.cuda.stream(comm):
                comm.wait_event(done)
                send_out[g][:peer_valid].copy_(out[peer * t:peer * t + peer_valid])
                rx.post(groups + g, comm)
                rx.wait(groups + g, comm)
                buf.outputs[g][peer].copy_(recv_out[g])
        caller.wait_stream(comm)
        for out in keep:
            out.record_stream(comm)
        if rx.error():
            raise RuntimeError(f"{self.name}: transport error")

    def _run_nccl(self, xs, attention: Attention, length: int, sizes, buf: _Buffers) -> None:
        """The same schedule over NCCL: every group's input exchange is one batch_isend_irecv queued on the exchange
        stream after the pack; each output goes back with its own call once its attention is done."""
        n, world, rank, comm, group = len(xs), self.world, self.rank, self.stream, self.group
        t, d = xs[0].shape[0], xs[0].shape[2]
        peers = [(r, dist.get_global_rank(group, r)) for r in range(world) if r != rank]
        caller = torch.cuda.current_stream()
        if buf.sends is None:
            if buf.uniform:
                buf.sends_all = torch.empty_like(buf.inputs_all)
                buf.sends = list(buf.sends_all.unbind(0))
            else:
                buf.sends = [torch.empty_like(x) for x in buf.inputs]
        self._pack(xs, sizes, buf, lambda i: [(r, buf.sends_all[:, i, r]) for r, _ in peers],
                   lambda g, i: [(r, buf.sends[g][i, r]) for r, _ in peers])
        ready = [torch.cuda.Event() for _ in sizes]
        comm.wait_stream(caller)
        with torch.cuda.stream(comm):
            for g in range(len(sizes)):
                ops = []
                for i in range(n):
                    for r, global_r in peers:
                        ops.append(dist.P2POp(dist.isend, buf.sends[g][i, r], global_r, group))
                        ops.append(dist.P2POp(dist.irecv, buf.inputs[g][i, r], global_r, group))
                for work in dist.batch_isend_irecv(ops):
                    work.wait()
                ready[g].record(comm)
        padded = world * t
        for g, c in enumerate(sizes):
            caller.wait_event(ready[g])
            out = attention(buf.inputs[g].view(n, padded, c, d)[:, :length], g)
            out = out.reshape(out.shape[-3:])
            if length < padded:
                out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, padded - length))
            buf.outputs[g][rank].copy_(out[rank * t:(rank + 1) * t])
            done = torch.cuda.Event()
            done.record(caller)
            with torch.cuda.stream(comm):
                comm.wait_event(done)
                ops = []
                for r, global_r in peers:
                    ops.append(dist.P2POp(dist.isend, out[r * t:(r + 1) * t], global_r, group))
                    ops.append(dist.P2POp(dist.irecv, buf.outputs[g][r], global_r, group))
                for work in dist.batch_isend_irecv(ops):
                    work.wait()
            out.record_stream(comm)
        caller.wait_stream(comm)


class FusedHeadPipeline:
    """sm120_attention_compute_overlapping's HeadPipeline structure with its NCCL all-to-alls replaced by RDMA (2 ranks),
    kept for comparison with :class:`HeadGroupPipeline` (docs/RESULTS_CN.md).

    As there: per head group ``i`` an input stream packs q, k, v into one fused ``[t, c, 3d]`` payload for the peer and
    exchanges it, the caller stream runs the attention on the fused ``[world*t, c, 3d]`` payload's three views, and an
    output stream sends the group's output rows back and writes the received rows into the result; the input and output
    channels are separate (here: separate slots, the transport keeps them apart). Here the transfers are
    :mod:`ulysses_head_pipeline.spark_rdma` slots (no GPU kernel, no SM): the pack writes the registered send slot, the
    copy engine moves arrivals into device memory (the GPU does not keep host-pinned memory in L2).
    ``overlap=False`` runs everything on the caller stream (sm120's serial mode). ``attention(q, k, v)`` takes and
    returns ``[S, c, d]``.
    """

    def __init__(self, group, shape: tuple[int, int, int], dtype: torch.dtype, device: torch.device,
                 schedule: Sequence[int], **rdma_options):
        from .spark_rdma import RdmaTransport  # noqa: PLC0415
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        if self.world != 2:
            raise ValueError("the RDMA transport connects two ranks")
        self.peer = 1 - self.rank
        self.t, self.heads, self.d = shape
        self.h = self.heads // self.world
        self.schedule = tuple(schedule)
        if min(self.schedule) <= 0 or sum(self.schedule) != self.h:
            raise ValueError(f"schedule {self.schedule} must be positive and sum to {self.h}")
        self.offsets = [sum(self.schedule[:i]) for i in range(len(self.schedule))]
        self.dtype, self.device = dtype, torch.device(device)
        es = torch.empty((), dtype=dtype).element_size()
        t, d = self.t, self.d
        bq = [t * c * 3 * d * es for c in self.schedule]
        self.in_offsets = [sum(bq[:i]) for i in range(len(bq))]
        self.out_offsets = [sum(bq) + t * off * d * es for off in self.offsets]
        slots = ([(o, o, b) for o, b in zip(self.in_offsets, bq)]
                 + [(o, o, t * c * d * es) for o, c in zip(self.out_offsets, self.schedule)])
        self.rx = RdmaTransport(group, 4 * t * self.h * d * es, slots, **rdma_options)
        self.payloads = [torch.empty(self.world, t, c, 3 * d, dtype=dtype, device=self.device) for c in self.schedule]
        self.output = torch.empty(t, self.world, self.h, d, dtype=dtype, device=self.device)
        self.ins = torch.cuda.Stream(device=self.device)
        self.outs = torch.cuda.Stream(device=self.device)

    def close(self) -> None:
        self.rx.close()

    def run(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention, overlap: bool = True) -> torch.Tensor:
        t, w, h, d, rank, peer, rx = self.t, self.world, self.h, self.d, self.rank, self.peer, self.rx
        n = len(self.schedule)
        caller = torch.cuda.current_stream(self.device)
        ins, outs = (self.ins, self.outs) if overlap else (caller, caller)
        ins.wait_stream(caller)
        outs.wait_stream(caller)
        views = [x.view(t, w, h, d) for x in (q, k, v)]
        keep = []
        for i, (off, c) in enumerate(zip(self.offsets, self.schedule)):
            payload = self.payloads[i]
            with torch.cuda.stream(ins):
                send = rx.view("send", self.in_offsets[i], (t, c, 3 * d), self.dtype)
                for j, x in enumerate(views):
                    send[..., j * d:(j + 1) * d].copy_(x[:, peer, off:off + c])
                    payload[rank, :, :, j * d:(j + 1) * d].copy_(x[:, rank, off:off + c])
                rx.post(i, ins)
                rx.wait(i, ins)
                payload[peer].copy_(rx.view("recv", self.in_offsets[i], (t, c, 3 * d), self.dtype))
                ready = torch.cuda.Event()
                ready.record(ins)
            caller.wait_event(ready)
            fused = payload.view(w * t, c, 3 * d)
            result = attention(*(fused[..., j * d:(j + 1) * d] for j in range(3))).reshape(w, t, c, d)
            done = torch.cuda.Event()
            done.record(caller)
            with torch.cuda.stream(outs):
                outs.wait_event(done)
                self.output[:, rank, off:off + c].copy_(result[rank])
                rx.view("send", self.out_offsets[i], (t, c, d), self.dtype).copy_(result[peer])
                rx.post(n + i, outs)
                rx.wait(n + i, outs)
                self.output[:, peer, off:off + c].copy_(rx.view("recv", self.out_offsets[i], (t, c, d), self.dtype))
            keep.append(result)
        caller.wait_stream(outs)
        for x in keep:
            x.record_stream(outs)
        if rx.error():
            raise RuntimeError("RDMA transport error")
        return self.output.view(t, self.heads, d).clone()
