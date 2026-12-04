"""Device-independent topology, storage bounds and chunk plans for RDMA."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True, slots=True)
class CollectiveContractError(RuntimeError):
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class Pair:
    left: int
    right: int
    port: int


def pair_schedule(ranks: tuple[int, ...], base_port: int) -> tuple[Pair, ...]:
    """Assign two consecutive ports to each globally ordered unordered pair."""
    if len(set(ranks)) != len(ranks) or min(ranks, default=-1) < 0:
        raise CollectiveContractError("ranks must be distinct nonnegative global ranks")
    pairs = tuple(combinations(sorted(ranks), 2))
    if base_port < 1024 or base_port + 2 * len(pairs) > 65536:
        raise CollectiveContractError("RDMA port range must fit unprivileged TCP ports")
    return tuple(Pair(a, b, base_port + 2 * index) for index, (a, b) in enumerate(pairs))


@dataclass(frozen=True, slots=True)
class SlotLayout:
    sizes: tuple[int, ...] = (8, 256, 4096, 65536, 1048576)

    def __post_init__(self) -> None:
        if not self.sizes or tuple(sorted(set(self.sizes))) != self.sizes:
            raise CollectiveContractError("slot sizes must be strictly increasing")
        if any(size < 8 or size & (size - 1) for size in self.sizes) or self.sizes[-1] > 16 * 1024**2:
            raise CollectiveContractError("slot sizes must be powers of two from 8 bytes to 16 MiB")

    @property
    def bytes_per_buffer(self) -> int:
        return sum(self.sizes)

    @property
    def slots(self) -> tuple[tuple[int, int, int], ...]:
        return tuple((sum(self.sizes[:i]), sum(self.sizes[:i]), size) for i, size in enumerate(self.sizes))

    def allocation_bytes(self, world: int) -> int:
        """Pinned send+receive storage and two uint32 flags per slot, per peer."""
        return max(world - 1, 0) * (2 * self.bytes_per_buffer + 8 * len(self.sizes))


@dataclass(frozen=True, slots=True)
class ExchangeSize:
    send: int
    receive: int
    element_bytes: int


@dataclass(frozen=True, slots=True)
class Chunk:
    slot: int
    offset: int
    send: int
    receive: int


def chunk_rounds(size: ExchangeSize, slots: tuple[int, ...]) -> Iterator[Chunk]:
    """Both endpoints use max(send,receive), so asymmetric transfers stay paired."""
    if min(size.send, size.receive) < 0 or size.element_bytes not in (1, 2, 4, 8):
        raise CollectiveContractError("invalid element count or unsupported element width")
    capacity = slots[-1] // size.element_bytes
    for offset in range(0, max(size.send, size.receive), capacity):
        send, receive = (
            min(capacity, max(0, size.send - offset)),
            min(capacity, max(0, size.receive - offset)),
        )
        required = max(send, receive) * size.element_bytes
        slot = next(i for i, count in enumerate(slots) if count >= required)
        yield Chunk(slot, offset, send, receive)
