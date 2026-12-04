"""Head-group pipelined Ulysses attention (compute of one head group overlaps the exchanges of the others), over NCCL
or over RDMA from host-pinned buffers (DGX Spark)."""
from .pipeline import FusedHeadPipeline
from .mesh import HeadGroupPipeline

__all__ = ["FusedHeadPipeline", "HeadGroupPipeline"]
