"""Reference object agreement and one-collective bounded CPU tensor agreement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, assert_never

import torch
import torch.distributed as dist

from .collective_contract import Descriptor
from .collective_modes import H3PipelineStartup, StartupContract, validate_startup
from .collective_plan import CollectiveContractError
from .collective_wire import PACKET_BYTES, decode_descriptor, encode_descriptor

if TYPE_CHECKING:
    from .collective_buffers import CollectiveConfig


class Agreement(Protocol):
    def exchange(self, descriptor: Descriptor) -> list[Descriptor]: ...


@dataclass(frozen=True, slots=True)
class ObjectAgreement:
    group: dist.ProcessGroup
    world: int

    def exchange(self, descriptor: Descriptor) -> list[Descriptor]:
        gathered: list[Descriptor | None] = [None] * self.world
        dist.all_gather_object(gathered, descriptor, group=self.group)
        if any(item is None for item in gathered):
            raise CollectiveContractError("control group did not supply every descriptor")
        return [item for item in gathered if item is not None]


class TensorAgreement:
    """Own reusable bounded CPU byte buffers; callers serialize access per collective."""

    def __init__(self, group: dist.ProcessGroup, world: int) -> None:
        self.group = group
        self.world = world
        self.send_storage = bytearray(PACKET_BYTES)
        self.receive_storage = bytearray(world * PACKET_BYTES)
        self.send = torch.frombuffer(self.send_storage, dtype=torch.uint8)
        self.receive = torch.frombuffer(self.receive_storage, dtype=torch.uint8)

    def exchange(self, descriptor: Descriptor) -> list[Descriptor]:
        """One fixed-size Gloo exchange also transports local encoding error packets."""
        self.send_storage[:] = encode_descriptor(descriptor)
        dist.all_gather_into_tensor(self.receive, self.send, group=self.group)
        received = memoryview(self.receive_storage)
        return [
            decode_descriptor(received[rank * PACKET_BYTES : (rank + 1) * PACKET_BYTES])
            for rank in range(self.world)
        ]


def make_agreement(config: CollectiveConfig) -> Agreement:
    match config.performance.control:
        case "object":
            return ObjectAgreement(config.control_group, len(config.global_ranks))
        case "tensor":
            return TensorAgreement(config.control_group, len(config.global_ranks))
        case unreachable:
            assert_never(unreachable)


def agree_startup(config: CollectiveConfig) -> None:
    """Use the same protocol on every rank before any mode-dependent collective."""
    local = StartupContract(
        config.global_ranks, config.base_port, config.layout.sizes, config.performance,
        h3=H3PipelineStartup.from_environment(),
    )
    gathered: list[StartupContract | None] = [None] * len(config.global_ranks)
    dist.all_gather_object(gathered, local, group=config.control_group)
    if any(item is None for item in gathered):
        raise CollectiveContractError("control group did not supply every startup contract")
    validate_startup([item for item in gathered if item is not None])
