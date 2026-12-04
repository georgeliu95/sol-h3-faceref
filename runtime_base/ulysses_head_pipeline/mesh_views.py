"""Cached per-peer registered-buffer views; no allocation during attention."""
from dataclasses import dataclass
from typing import Protocol

import torch

from .mesh_buffers import SlotLayout


class Transport(Protocol):
    def view(self, which: str, offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor: ...
    def post(self, slot: int, stream: torch.cuda.Stream | None = None) -> None: ...
    def wait(self, slot: int, stream: torch.cuda.Stream | None = None) -> None: ...
    def error(self) -> int: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class PeerViews:
    send_inputs: tuple[tuple[torch.Tensor, ...], ...]
    recv_inputs: tuple[tuple[torch.Tensor, ...], ...]
    send_outputs: tuple[torch.Tensor, ...]
    recv_outputs: tuple[torch.Tensor, ...]
    send_all: tuple[torch.Tensor, ...]

    @classmethod
    def create(cls, rx: Transport, layout: SlotLayout, n: int, sizes: tuple[int, ...],
               t: int, d: int, dtype: torch.dtype) -> "PeerViews":
        """Build views once, including the uniform-group bulk packing view."""
        groups = len(sizes)
        send = tuple(tuple(rx.view("send", layout.offsets[g], (n, t, c, d), dtype).unbind(0))
                     for g, c in enumerate(sizes))
        recv = tuple(tuple(rx.view("recv", layout.offsets[g], (n, t, c, d), dtype).unbind(0))
                     for g, c in enumerate(sizes))
        outputs_send = tuple(rx.view("send", layout.offsets[groups + g], (t, c, d), dtype)
                             for g, c in enumerate(sizes))
        outputs_recv = tuple(rx.view("recv", layout.offsets[groups + g], (t, c, d), dtype)
                             for g, c in enumerate(sizes))
        bulk = tuple(rx.view("send", 0, (groups, n, t, sizes[0], d), dtype).unbind(1)) if len(set(sizes)) == 1 else ()
        return cls(send, recv, outputs_send, outputs_recv, bulk)


class PeerMesh:
    """Own mutable transport lifetimes and fixed cached views for one shape."""

    def __init__(self, transports: dict[int, Transport], views: dict[int, PeerViews]) -> None:
        self.transports = transports
        self.views = views

    def close(self) -> None:
        for transport in self.transports.values():
            transport.close()

    def error(self) -> int:
        return int(any(transport.error() for transport in self.transports.values()))
