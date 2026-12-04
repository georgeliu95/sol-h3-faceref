"""Pure topology and slot layout contracts for the bounded RDMA mesh."""
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True, slots=True)
class MeshContractError(ValueError):
    detail: str

    def __str__(self) -> str:
        return self.detail


def pairs(world: int) -> tuple[tuple[int, int], ...]:
    """All unordered CP-rank pairs, in the collective construction order."""
    if world not in (2, 4, 8):
        raise MeshContractError(f"RDMA mesh requires 2, 4, or 8 ranks, got {world}")
    return tuple(combinations(range(world), 2))


def pair_port(base: int, world: int, a: int, b: int) -> int:
    """Reserve two consecutive rail ports per unordered pair."""
    topology = pairs(world)
    pair = (min(a, b), max(a, b))
    if pair not in topology or base < 1024 or base + 2 * len(topology) - 1 > 65535:
        raise MeshContractError(f"invalid pair/port range: {pair}, base={base}")
    return base + 2 * topology.index(pair)


def valid_tokens(length: int, shard: int, rank: int) -> int:
    """Number of valid prefix tokens owned by one rank."""
    return max(0, min(shard, length - rank * shard))


@dataclass(frozen=True, slots=True)
class SlotLayout:
    offsets: tuple[int, ...]
    slots: tuple[tuple[int, int, int], ...]
    nbytes: int

    @classmethod
    def create(cls, n: int, sizes: tuple[int, ...], t: int, d: int, element_size: int) -> "SlotLayout":
        """Inputs then outputs; each peer owns a separate pair of buffers."""
        if not sizes or min(n, t, d, element_size, *sizes) <= 0 or len(sizes) * 2 > 64:
            raise MeshContractError("positive dimensions and at most 32 head groups required")
        chunks = tuple(n * t * c * d * element_size for c in sizes) + tuple(
            t * c * d * element_size for c in sizes)
        offsets: list[int] = []
        total = 0
        for chunk in chunks:
            offsets.append(total)
            total += chunk
        return cls(tuple(offsets), tuple((o, o, size) for o, size in zip(offsets, chunks)), total)
