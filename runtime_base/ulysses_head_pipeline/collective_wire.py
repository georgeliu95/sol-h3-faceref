"""Fixed-size descriptor codec; local encoding failures remain collective messages."""

from __future__ import annotations

import struct
from typing import Final

from .collective_contract import Descriptor, Operation
from .collective_plan import CollectiveContractError

PACKET_BYTES: Final = 4096
MAX_RANKS: Final = 64
MAX_DIMS: Final = 32
MAX_ISSUES: Final = 16
_MAGIC: Final = 0x534F4C52
_VERSION: Final = 1
_HEADER: Final = struct.Struct("<4q")
_META: Final = struct.Struct("<10q")
_OPERATIONS: Final[tuple[Operation, ...]] = ("broadcast", "gather", "all_to_all", "reduce")


def _packet(status: int, body: bytes = b"") -> bytes:
    header = _HEADER.pack(_MAGIC, _VERSION, status, len(body))
    return header + body + bytes(PACKET_BYTES - len(header) - len(body))


def encode_descriptor(value: Descriptor) -> bytes:
    """Encode fully or emit a bounded error; never leave peers before their collective."""
    vectors = (value.ranks, value.shape, value.sends, value.receives)
    if any(
        len(vector) > limit
        for vector, limit in zip(vectors, (MAX_RANKS, MAX_DIMS, MAX_RANKS, MAX_RANKS), strict=True)
    ):
        return _packet(1)
    if (
        len(value.dtype) > 64
        or len(value.reduction) > 32
        or len(value.issues) > MAX_ISSUES
        or any(len(issue) > 2048 for issue in value.issues)
    ):
        return _packet(1)
    integers = (value.sequence, value.source, *(number for vector in vectors for number in vector))
    if any(number < -(2**63) or number >= 2**63 for number in integers):
        return _packet(2)
    if value.operation not in _OPERATIONS:
        return _packet(3)
    try:
        dtype, reduction = value.dtype.encode("utf-8"), value.reduction.encode("utf-8")
        issues = tuple(issue.encode("utf-8") for issue in value.issues)
    except UnicodeEncodeError:
        return _packet(3)
    if len(dtype) > 64 or len(reduction) > 32:
        return _packet(1)
    meta = _META.pack(
        value.sequence,
        _OPERATIONS.index(value.operation),
        value.source,
        *(len(vector) for vector in vectors),
        len(dtype),
        len(reduction),
        len(issues),
    )
    parts = [meta, *(struct.pack(f"<{len(vector)}q", *vector) for vector in vectors), dtype, reduction]
    for issue in issues:
        parts.extend((struct.pack("<I", len(issue)), issue))
    size = sum(map(len, parts))
    if size > PACKET_BYTES - _HEADER.size:
        return _packet(1)
    return _packet(0, b"".join(parts))


class _Reader:
    """Consume a bounded packet body once, checking every length before reading."""

    def __init__(self, data: memoryview) -> None:
        self.data = data
        self.position = 0

    def read(self, size: int) -> memoryview:
        if size < 0 or self.position + size > len(self.data):
            raise CollectiveContractError("truncated descriptor packet body")
        result = self.data[self.position : self.position + size]
        self.position += size
        return result

    def numbers(self, size: int) -> tuple[int, ...]:
        return struct.unpack(f"<{size}q", self.read(size * 8))

    def text(self, size: int) -> str:
        return bytes(self.read(size)).decode("utf-8")


def decode_descriptor(packet: bytes | memoryview) -> Descriptor:
    """Decode identical gathered packets on every rank before normal validation."""
    if len(packet) != PACKET_BYTES:
        raise CollectiveContractError("descriptor packet has an invalid fixed size")
    magic, version, status, size = _HEADER.unpack_from(packet)
    if magic != _MAGIC or version != _VERSION:
        raise CollectiveContractError("descriptor wire version or magic mismatch")
    if status:
        raise CollectiveContractError(f"a rank rejected descriptor encoding (wire status {status})")
    if size < _META.size or size > PACKET_BYTES - _HEADER.size:
        raise CollectiveContractError("descriptor body length is outside its fixed packet")
    reader = _Reader(memoryview(packet)[_HEADER.size : _HEADER.size + size])
    sequence, operation, source, nranks, ndim, nsends, nreceives, ndtype, nreduce, nissues = reader.numbers(
        10
    )
    counts = (nranks, ndim, nsends, nreceives, ndtype, nreduce, nissues)
    limits = (MAX_RANKS, MAX_DIMS, MAX_RANKS, MAX_RANKS, 64, 32, MAX_ISSUES)
    if any(count < 0 or count > limit for count, limit in zip(counts, limits, strict=True)):
        raise CollectiveContractError("descriptor field length exceeds the wire contract")
    if operation < 0 or operation >= len(_OPERATIONS):
        raise CollectiveContractError("descriptor operation code is unsupported")
    ranks, shape, sends, receives = (reader.numbers(count) for count in counts[:4])
    try:
        dtype, reduction = reader.text(ndtype), reader.text(nreduce)
        issues = tuple(reader.text(struct.unpack("<I", reader.read(4))[0]) for _ in range(nissues))
    except UnicodeDecodeError as exc:
        raise CollectiveContractError("descriptor text is not UTF-8") from exc
    if reader.position != size:
        raise CollectiveContractError("descriptor has unparsed trailing payload")
    return Descriptor(
        sequence,
        _OPERATIONS[operation],
        ranks,
        dtype,
        shape,
        sends,
        receives,
        source=source,
        reduction=reduction,
        issues=issues,
    )
