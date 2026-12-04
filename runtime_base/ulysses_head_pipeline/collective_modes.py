"""Explicit opt-in performance modes and the common startup agreement contract."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from .collective_plan import CollectiveContractError, SlotLayout

ControlMode = Literal["object", "tensor"]
ChunkMiB = Literal[1, 2, 4, 8]


@dataclass(frozen=True, slots=True)
class CollectivePerformance:
    control: ControlMode = "object"
    batched: bool = False
    issues: tuple[str, ...] = ()
    chunk_mib: ChunkMiB = 1
    parallel_peers: bool = False

    @classmethod
    def from_environment(cls) -> CollectivePerformance:
        """Retain parse errors for all-rank startup rejection rather than exiting one rank."""
        controls: dict[str, ControlMode] = {"object": "object", "tensor": "tensor"}
        chunks: dict[str, ChunkMiB] = {"1": 1, "2": 2, "4": 4, "8": 8}
        chunk = os.environ.get("SPARK_RDMA_CHUNK_MIB", "1")
        control = os.environ.get("SPARK_RDMA_CONTROL", "object")
        batched = os.environ.get("SPARK_RDMA_BATCHED", "0")
        parallel = os.environ.get("SPARK_RDMA_PARALLEL_PEERS", "0")
        issues: list[str] = []
        if control not in controls:
            issues.append("SPARK_RDMA_CONTROL must be object or tensor")
        if batched not in ("0", "1"):
            issues.append("SPARK_RDMA_BATCHED must be 0 or 1")
        if chunk not in chunks:
            issues.append("SPARK_RDMA_CHUNK_MIB must be 1, 2, 4, or 8")
        if parallel not in ("0", "1"):
            issues.append("SPARK_RDMA_PARALLEL_PEERS must be 0 or 1")
        if parallel == "1" and batched != "1":
            issues.append("parallel RDMA peers require SPARK_RDMA_BATCHED=1")
        return cls(
            controls.get(control, "object"),
            batched == "1",
            tuple(issues),
            chunk_mib=chunks.get(chunk, 1),
            parallel_peers=parallel == "1",
        )

    def slot_layout(self) -> SlotLayout:
        """Derive environment-controlled slots; explicit CollectiveConfig.layout stays authoritative."""
        if type(self.chunk_mib) is not int or self.chunk_mib not in (1, 2, 4, 8):
            raise CollectiveContractError("RDMA chunk capacity must be 1, 2, 4, or 8 MiB")
        sizes = (8, 256, 4096, 65536, *(1 << power for power in range(20, 20 + self.chunk_mib.bit_length())))
        return SlotLayout(sizes)


@dataclass(frozen=True, slots=True)
class H3PipelineStartup:
    groups: int = 1
    uneven: bool = False
    issues: tuple[str, ...] = ()

    @classmethod
    def from_environment(cls) -> H3PipelineStartup:
        """Carry invalid settings to the common agreement before attention can branch."""
        raw_groups = os.environ.get("SPARK_CP_H3_PIPELINE_GROUPS", "1")
        raw_uneven = os.environ.get("SPARK_CP_H3_PIPELINE_UNEVEN", "0")
        issues: list[str] = []
        try:
            groups = int(raw_groups)
        except ValueError:
            groups = 1
            issues.append("SPARK_CP_H3_PIPELINE_GROUPS must be a positive integer")
        if groups <= 0:
            issues.append("SPARK_CP_H3_PIPELINE_GROUPS must be a positive integer")
        if raw_uneven not in ("0", "1"):
            issues.append("SPARK_CP_H3_PIPELINE_UNEVEN must be 0 or 1")
        return cls(groups, raw_uneven == "1", tuple(issues))


@dataclass(frozen=True, slots=True)
class StartupContract:
    ranks: tuple[int, ...]
    base_port: int
    slots: tuple[int, ...]
    performance: CollectivePerformance
    h3: H3PipelineStartup = H3PipelineStartup()


def validate_startup(values: list[StartupContract]) -> None:
    """Every rank sees the same options before selecting a control wire protocol."""
    if not values:
        raise CollectiveContractError("no RDMA startup contracts were gathered")
    for value in values:
        if value.h3.issues:
            raise CollectiveContractError(f"H3 pipeline configuration rejected: {value.h3.issues}")
        if type(value.h3.groups) is not int or value.h3.groups <= 0 or type(value.h3.uneven) is not bool:
            raise CollectiveContractError("H3 pipeline requires positive groups and a boolean uneven flag")
        if value.performance.issues:
            raise CollectiveContractError(
                f"RDMA performance configuration rejected: {value.performance.issues}"
            )
        if value.performance.control not in ("object", "tensor"):
            raise CollectiveContractError("unsupported RDMA control protocol")
        if type(value.performance.batched) is not bool:
            raise CollectiveContractError("RDMA batched option must be a boolean")
        if type(value.performance.chunk_mib) is not int or value.performance.chunk_mib not in (1, 2, 4, 8):
            raise CollectiveContractError("unsupported RDMA chunk capacity")
        if type(value.performance.parallel_peers) is not bool:
            raise CollectiveContractError("parallel RDMA peers option must be a boolean")
        if value.performance.parallel_peers and not value.performance.batched:
            raise CollectiveContractError("parallel RDMA peers require batched exchanges")
        if value != values[0]:
            raise CollectiveContractError("ranks disagree on RDMA ports, slots, performance modes, or H3 pipeline configuration")
