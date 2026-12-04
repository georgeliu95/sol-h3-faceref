"""Single-node tensor collectives, using the process group's configured backend."""
from torch.distributed import all_gather, all_gather_into_tensor, all_reduce, all_to_all_single, broadcast


def close() -> None:
    """Process group lifetime is managed by the launcher."""
